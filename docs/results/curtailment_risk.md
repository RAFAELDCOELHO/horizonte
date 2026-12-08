# Risco de corte (constrained-off) D+1 por usina

**Veredito:** O modelo logistico supera a climatologia (IC do BSS acima de 0) em: cacimbas, malhadinha. Ressalva: contra a taxa movel de 30 dias (baseline mais forte) o ganho e sem significancia (BSS +0.043, IC -0.025 a +0.110); parte do ganho sobre a climatologia e deriva da taxa base, nao previsao do dia.

Emissao D 13:00 (UTC-3) para o dia D+1; alvo = ha corte *relevante* no dia
(MWh cortados, todos os motivos ONS, > 5% da energia potencial
= gerado + cortado) e MWh esperados. Backtest walk-forward mensal, alvos
2025-01-02 a 2026-10-12, refit no inicio de cada mes so com rotulos ja
publicados (dia-alvo <= inicio do mes - 1 dia).

## Regra de ouro (point-in-time)
- Corte historico: o CSV mensal do ONS e reescrito ~12:07 BRT com D-1 completo;
  lag 1 => ultimo dia usado = D-1. Gate fail-closed
  (`assert_curtailment_point_in_time`); teste que envenena todos os dados apos o
  corte de publicacao e exige features identicas
  (`tests/models/test_curtailment_risk.py`).
- Geracao prevista (q50 do dia-alvo) e vento NWP (100 m) vem do mesmo quadro D+1
  da previsao da usina (obs <= D-1 23:00, NWP disponivel ate D 13:00); as linhas
  precisam mirar exatamente D+1 (`LeakageError` caso contrario).
- Calendario do dia-alvo (sab, dom, feriado nacional, vespera, pos, ponte, mes).
- Limite da retroativa: meses antigos do CSV foram reprocessados pelo ONS (versao
  consolidada, nao a 1a publicacao): pequeno look-ahead nao removivel sem arquivo
  de versoes. Um estudo previo mostrou lag 2 rendendo igual ao lag 1.

## Backtest (BSS vs climatologia mes x dow; IC 95% bootstrap por blocos de 7 dias)
| plant / method | days | base rate | Brier | BSS vs clim. (95% CI) | AUC | MAE MWh / clim. |
|---|---|---|---|---|---|---|
| cacimbas / logistic | 649 | 0.66 | 0.222 | +0.186 (+0.080, +0.292) | 0.678 | 111.3 / 122.9 |
| cacimbas / LightGBM | 649 | 0.66 | 0.221 | +0.190 (+0.107, +0.278) | 0.681 | 111.7 / 122.9 |
| cacimbas / persistence | 649 | 0.66 | 0.359 | -0.318 (-0.547, -0.087) | 0.602 | 137.1 / 122.9 |
| cacimbas / taxa 30 d | 649 | 0.66 | 0.227 | +0.166 (+0.053, +0.267) | 0.600 | — / 122.9 |
| malhadinha / logistic | 649 | 0.68 | 0.185 | +0.515 (+0.418, +0.601) | 0.767 | 33.4 / 45.3 |
| malhadinha / LightGBM | 649 | 0.68 | 0.200 | +0.474 (+0.387, +0.557) | 0.743 | 34.8 / 45.3 |
| malhadinha / persistence | 649 | 0.68 | 0.304 | +0.204 (+0.008, +0.376) | 0.651 | 38.3 / 45.3 |
| malhadinha / taxa 30 d | 649 | 0.68 | 0.198 | +0.481 (+0.366, +0.579) | 0.700 | — / 45.3 |
| pooled / logistic | 1298 | 0.67 | 0.203 | +0.378 (+0.293, +0.466) | 0.726 | 72.3 / 84.1 |
| pooled / LightGBM | 1298 | 0.67 | 0.211 | +0.356 (+0.284, +0.428) | 0.713 | 73.3 / 84.1 |
| pooled / persistence | 1298 | 0.67 | 0.331 | -0.013 (-0.195, +0.162) | 0.626 | 87.7 / 84.1 |
| pooled / taxa 30 d | 1298 | 0.67 | 0.212 | +0.350 (+0.246, +0.445) | 0.653 | — / 84.1 |

MAE MWh: modelo (hurdle: P x parcela cortada | corte x geracao prevista) / climatologia.
"persistence" = "amanha igual a hoje" (corte relevante em D-1 => 1, senao 0);
seu MAE de MWh e o corte em D-1 (veja `mwh_persist` no parquet do backtest).
Climatologia = taxa por mes x dow com encolhimento para a taxa do dow e a global
(K=4 pseudo-obs.), ajustada so com dias ja publicados desde 2024-02.

## Contra um baseline mais forte: taxa dos ultimos 30 dias
A climatologia mes x dow tem pouca historia (2024-02 em diante: o mes de 2025 quase
nunca tem um ano anterior) e a taxa base subiu no periodo; a taxa movel de 30 dias
(clipada em [0,02, 0,98]) acompanha essa deriva. BSS da logistica contra ela:

| escopo | Brier da taxa 30 d | BSS logistica vs taxa 30 d (IC 95%) |
|---|---|---|
| cacimbas | 0.227 | +0.023 (-0.056, +0.102) |
| malhadinha | 0.198 | +0.066 (-0.013, +0.141) |
| pooled | 0.212 | +0.043 (-0.025, +0.110) |

## Confiabilidade (logistica, pooled, decis)
| decil | prob. media | freq. observada | n |
|---|---|---|---|
| 1 | 0.120 | 0.285 | 130 |
| 2 | 0.275 | 0.538 | 130 |
| 3 | 0.406 | 0.585 | 130 |
| 4 | 0.506 | 0.589 | 129 |
| 5 | 0.582 | 0.638 | 130 |
| 6 | 0.655 | 0.608 | 130 |
| 7 | 0.731 | 0.822 | 129 |
| 8 | 0.805 | 0.831 | 130 |
| 9 | 0.889 | 0.892 | 130 |
| 10 | 0.963 | 0.908 | 130 |

## Sensibilidade ao limiar (10% da energia potencial), logistica
| escopo | base | BSS (IC 95%) |
|---|---|---|
| cacimbas | 0.52 | +0.168 (+0.062, +0.272) |
| malhadinha | 0.59 | +0.465 (+0.367, +0.553) |
| pooled | 0.56 | +0.336 (+0.247, +0.419) |

## Emissao
Niveis: baixo p < 0.35, medio p < 0.65, alto acima (a taxa
base do periodo e 0,5 a 0,7, entao os cortes ficam em torno dela).
Fatores: "feriado"/"domingo"
(calendario), "corte alto nos ultimos dias" (corte 7 d no top quartil do treino),
"vento forte previsto" (vento NWP medio do dia no top quartil do treino); so listados
quando a fonte e o modelo. `source`: `modelo` se o IC do BSS da usina > 0, senao
`climatologia`.

Comando do workflow diario (depois de `forecast_plants.py`, que grava o log D+1):

    PYTHONPATH=src:scripts python scripts/curtailment_risk.py --stage issue
