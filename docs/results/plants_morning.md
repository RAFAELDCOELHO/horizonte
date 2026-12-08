# Atualizacao da manha por usina — walk-forward honesto

**Veredito: publica** para malhadinha/amanha.

Magnitude: o ganho em RMSE horario fica entre -6.0% e 4.0%, mesmo onde e `util` (negativo: a manha perde para a emissao anterior); e um refinamento, nao uma mudanca de patamar (so a rodada de NWP muda, sem observacao nova).

Emissao as 06:30 BRT de D: resto de hoje (07-23 h) e amanha (00-23 h). Corte
de observacao D-2 23:00; NWP = versao mais fresca de (1, 2) disponivel as
06:30 (init + 8 h). LightGBM quantil + NWP no ponto da usina (GFS, mais IFS e
ICON onde `docs/results/multi_nwp_extend.md` os promoveu: coluna NWP), um
modelo por horizonte, treino desde 2024-03, refit mensal, teste com dia de
emissao (vespera) >= 2025-01-01. Nada foi ajustado no teste.

**Criterio (fixado antes):** util = limite inferior do IC 95% (bootstrap por dia) do ganho em RMSE sobre a emissao anterior > 0 E do skill vs persistencia > 0.
Emissao anterior: hoje = D+1 de producao da vespera (receita + conjunto
eolico); amanha = semana travada da vespera (lead 2, multi-NWP onde
promovido). Ganho =
1 − RMSE(manha)/RMSE(anterior) nas mesmas horas;
persistencia = mesma hora de D-2 (ultimo dia completo conhecido as 06:30).

| usina | horizonte | NWP | dias | horas | RMSE manha (MW) | RMSE anterior (MW) | ganho (IC 95%) | ganho, IC por semana | skill vs persist. (IC 95%) | skill persist. da anterior | cobertura 80% | util |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cacimbas | hoje 07-23 h | GFS+IFS+ICON | 647 | 10912 | 17.48 | 16.75 | -0.044 (-0.074, -0.021) | (-0.084, -0.011) | 0.280 (0.244, 0.308) | 0.310 | 0.800 | nao |
| cacimbas | amanha | GFS+IFS+ICON | 646 | 15384 | 18.78 | 18.94 | 0.009 (-0.004, 0.022) | (-0.006, 0.019) | 0.298 (0.267, 0.325) | 0.292 | 0.801 | nao |
| malhadinha | hoje 07-23 h | GFS+IFS+ICON | 647 | 10912 | 4.99 | 4.71 | -0.060 (-0.093, -0.032) | (-0.120, -0.017) | 0.249 (0.202, 0.285) | 0.291 | 0.801 | nao |
| malhadinha | amanha | GFS+IFS+ICON | 646 | 15384 | 5.33 | 5.55 | 0.040 (0.028, 0.052) | (0.025, 0.055) | 0.271 (0.234, 0.304) | 0.241 | 0.799 | sim |

## Energia diaria (soma das horas do horizonte)

| usina | horizonte | dias | RMSE manha (MWh) | RMSE anterior (MWh) | ganho (IC 95%) | banda 10/90 do residuo (MWh) |
|---|---|---|---|---|---|---|
| cacimbas | hoje | 640 | 178.4 | 169.9 | -0.050 (-0.111, -0.001) | -128 / 227 |
| cacimbas | amanha | 638 | 251.9 | 256.6 | 0.018 (-0.014, 0.049) | -178 / 308 |
| malhadinha | hoje | 640 | 52.9 | 50.6 | -0.046 (-0.094, 0.004) | -47 / 34 |
| malhadinha | amanha | 638 | 76.5 | 83.2 | 0.080 (0.055, 0.107) | -57 / 68 |

## Amanha contra a emissao das 13 h de D (referencia, posterior a manha)

| usina | ganho da manha sobre a emissao das 13 h (IC 95%) |
|---|---|
| cacimbas | -0.067 (-0.087, -0.047) |
| malhadinha | -0.096 (-0.121, -0.074) |

## Antes e depois da troca da emissao anterior (D+1 de producao)

Antes: D+1 multi-NWP sem a receita (cache `plant_<id>_b_mnwp`). Depois: o D+1
de producao (LightGBM regularizado + vies recente; no eolico, 0,2 LightGBM +
0,8 media de AE, N-HiTS e TFT), lido de `calib_seed_<id>.parquet`. Em
"amanha" a referencia (semana, lead 2) nao mudou.

| usina | horizonte | RMSE anterior antes (MW) | ganho antes (IC 95%) | util antes | RMSE anterior depois (MW) | ganho depois (IC 95%) | util depois |
|---|---|---|---|---|---|---|---|
| cacimbas | hoje 07-23 h | 17.58 | 0.005 (-0.007, 0.017) | nao | 16.75 | -0.044 (-0.074, -0.021) | nao |
| cacimbas | amanha | 18.92 | 0.007 (-0.003, 0.016) | nao | 18.94 | 0.009 (-0.004, 0.022) | nao |
| malhadinha | hoje 07-23 h | 5.07 | 0.017 (0.004, 0.029) | sim | 4.71 | -0.060 (-0.093, -0.032) | nao |
| malhadinha | amanha | 5.56 | 0.042 (0.032, 0.053) | sim | 5.55 | 0.040 (0.028, 0.052) | sim |

## Ressalvas

- **Sem observacao nova.** As 06:30 o ONS so tem ate D-2 23:00; o que a manha
  traz sobre a vespera e **so a rodada de NWP mais nova**. Como o previous-runs
  entrega apenas a rodada do mesmo ciclo do dia, o ganho se limita as horas em
  que a versao 1 (rodada de 24 h depois) substitui a 2: hoje a partir de 09 h BRT
  (V >= 12z) e amanha 00-02 h e 09-23 h.
- **Rodada 00z de D (05:00 BRT) so entra onde o ciclo casa.** A rodada mais
  fresca de verdade nao e acessivel pelo arquivo para todas as horas; a emissao
  ao vivo usa o mesmo mapeamento, entao nao ha diferenca treino x servico.
- **Sem ajuste no teste.** Hiperparametros e criterio sao os do D+1/semana,
  fixados antes; `util = false` fica como esta.
- **IC otimista.** Bootstrap por dia trata os dias como independentes; vento e
  autocorrelacionado, o IC real e mais largo. As duas usinas do Ibiapaba
  (Bons Ventos da Serra) sao a mesma meteorologia: nao sao evidencia
  independente uma da outra.
- **Veredito por usina, evidencia unica.** Cacimbas e Malhadinha ficam no mesmo
  complexo e veem o mesmo vento: um ganho pequeno que passa o criterio numa e
  nao na outra deve ser lido como o mesmo efeito (de ~0 a ~2 %), nao como duas
  descobertas. A coluna "IC por semana" e uma sensibilidade (blocos de 7 dias),
  nao muda o criterio.
- **Paradas.** O backtest nao desconta paradas (nao ha historico); a previsao ao
  vivo desconta as de `config/outages.toml`.
- **Referencia "13 h de D para amanha".** E posterior a manha (mais 6,5 h de
  rodada e o dia D-1 da ONS), entao nao e adversaria justa: mostra quanto a
  previa da manha perde para a emissao das 13 h, nao e criterio de publicacao.
- **NWP de arquivo.** Treino e backtest usam "previous runs" (GFS, e IFS/ICON onde
  promovido); a emissao usa a Single Runs API com a mesma regra de disponibilidade
  (init + 8 h, valida para os tres modelos: a rodada 00z de D do IFS fica
  disponivel ~04:30 BRT, folga de ~2 h ate as 06:30). Horas com buracos no arquivo
  saem do treino e do teste. Na emissao, se uma rodada IFS/ICON falta ou tem buraco,
  o horizonte sai com o modelo so-GFS (gemeo `_m0_gfs`/`_m1_gfs`) e um WARNING; buraco
  no GFS recusa emitir.
