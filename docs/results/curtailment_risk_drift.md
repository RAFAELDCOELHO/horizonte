# Deriva de calibracao do risco de corte D+1: torneio L / L1 / L2 / L3

**Status:** criterio e competidores declarados ANTES de qualquer resultado (2026-10-15).
A secao de resultados, abaixo do marcador no fim desta parte, so foi escrita depois da
primeira execucao; esta parte nao foi alterada depois dela.

## Problema medido (docs/results/curtailment_risk.md, antes deste torneio)
A taxa de corte relevante sobe no tempo e a logistica de producao (L) a subestima: na
tabela de confiabilidade pooled o decil 1 preve 0,120 e observa 0,285; o decil 2 preve
0,275 e observa 0,538. Contra a taxa movel de 30 dias a logistica nao tem significancia
(BSS +0,043, IC 95% -0,025 a +0,110). O classificador horario de
`docs/results/curtailment_tournament.md` tambem subestimou a P media (0,29 contra 0,34
em Cacimbas), pelo mesmo motivo.

## Protocolo (identico ao backtest de producao)
Emissao D 13:00 UTC-3; alvo = corte relevante em D+1 (> 5 % da energia potencial);
walk-forward com refit mensal so com rotulos publicados (dia-alvo <= inicio do mes - 1
dia); lag 1 do CSV de corte; alvos 2025-01-02 ate o ultimo dia disponivel; mesmas linhas
de teste para todos os competidores; bootstrap por blocos de 7 dias (2000 reamostras,
seed 0). **A janela de teste NAO e holdout**: a deriva foi diagnosticada nela. O torneio
mede se a correcao estruturalmente corrige o que ja se viu, nao e estimativa fora da
amostra limpa; o primeiro holdout real sao as emissoes futuras.

## Competidores (parametros fixados agora, sem ajuste)
- **L**: logistica de producao (`make_pipeline(StandardScaler, LogisticRegression(C=0.3))`,
  14 colunas de `FEATURES`). Referencia; deve reproduzir Brier 0,222 (Cacimbas) e 0,185
  (Malhadinha), +-0,003.
- **L1**: L + a coluna `logit(taxa de corte relevante dos ultimos 30 dias publicados)`,
  clipada em [0,02, 0,98] antes do logit (a mesma `trail30` que ja e o baseline).
- **L2**: L com pesos de recencia no ajuste da logistica: peso = 0,5^(idade/120), idade em
  dias entre o dia-alvo do exemplo e o ultimo dia-alvo publicado no refit (meia-vida 120 d).
  O `StandardScaler` continua sem pesos.
- **L3**: L seguida de recalibracao de Platt (logistica de 1 variavel, sem penalidade,
  sobre `logit(p_L)`), por usina, ajustada walk-forward so nos ultimos 90 dias ja
  publicados antes do mes (dia-alvo em (inicio do mes - 1 - 90 d, inicio do mes - 1 d]),
  usando as previsoes fora da amostra que L efetivamente emitiu nesses dias (aquecimento
  de L a partir de 2024-11, o primeiro mes com quadro D+1 de producao (as previsoes da
  usina comecam em 2024-10-01); so alvos >= 2025-01-02 sao pontuados). Com menos de 30
  dias ou uma so classe nessa janela, a recalibracao e a identidade.
- MWh esperados: o mesmo hurdle de producao (`P x parcela cortada | corte x geracao
  prevista`) com a mesma parcela de L; so a P muda.

## Criterio (nao sera alterado)
Um desafiante e **promovido** somente se passar nos 5 gates:
1. Ganho de Brier sobre L (BSS vs L) com IC de 98,33 % (Bonferroni, 3 desafiantes,
   quantis 0,833 % / 99,167 % do bootstrap) > 0 no pooled **e** ganho pontual >= 0 em
   cada usina.
2. BSS contra a taxa movel de 30 dias com IC 95 % > 0 no pooled.
3. Ganho pontual de Brier sobre L > 0 em 2025 **e** em 2026 (pooled, por ano do dia-alvo).
4. ECE (10 bins, decis por contagem como na tabela de confiabilidade,
   `sum(n_b/N * |media p - freq. obs.|)`) menor que o de L no pooled.
5. MAE de MWh esperados (hurdle) nao pior que o de L em nenhuma usina.

Entre os que passarem nos 5, vence o de maior BSS vs L no pooled. Se nenhum passar, a
producao (L) fica, e isso e um resultado valido. Se houver vencedor, ele entra na
producao com TDD (teste de envenenamento point-in-time mantido e teste novo para a
coluna/recalibracao nova); `data/forecasts/**` nao e reescrito.

<!-- RESULTADOS -->
<!-- Gerado por scripts/experiments/curtailment_risk_drift.py; edite acima do marcador. -->

## Veredito
**Nenhum desafiante passa nos 5 gates: a logistica de producao (L) fica.** Gates passados: L1: g4; L2: g2, g4; L3: g2, g4. L2 e L3 aproximam a P media da taxa observada e reduzem o ECE, mas o ganho de Brier sobre L nao e distinguivel de zero e nao se sustenta nos dois anos; nenhum fecha o gate de MWh esperados. A deriva fica documentada, sem troca.

Alvos 2025-01-02 a 2026-10-13 (650 dias por usina, lag 1).
A janela nao e holdout (a deriva foi vista nela).

## L reproduz o baseline
Brier de L neste torneio contra o `walk_forward` de producao (esperado 0,222 Cacimbas,
0,185 Malhadinha, +-0,003); diferenca maxima de P entre os dois: 0.00e+00.

| usina | Brier producao | Brier L (torneio) | dias |
|---|---|---|---|
| cacimbas | 0.2211 | 0.2211 | 650 |
| malhadinha | 0.1846 | 0.1846 | 650 |

## Tabela de gates
| desafiante | 1. BSS vs L, IC 98,33 % > 0 e nenhuma usina pior | 2. BSS vs taxa 30 d, IC 95 % > 0 | 3. ganho > 0 em 2025 e 2026 | 4. ECE < ECE de L | 5. MAE MWh <= L em cada usina | passa |
|---|---|---|---|---|---|---|
| L1 | nao (BSS vs L +0.003, IC 98,33 % inf. -0.014; pior usina -0.0022) | nao (BSS +0.045, IC 95 % inf. -0.023) | nao (2025: -0.0007, 2026: +0.0024) | sim (ECE 0.085 vs L 0.096) | nao (cacimbas 111.5 vs 111.1; malhadinha 33.0 vs 33.3) | **nao** |
| L2 | nao (BSS vs L +0.020, IC 98,33 % inf. -0.015; pior usina +0.0030) | sim (BSS +0.061, IC 95 % inf. +0.003) | nao (2025: +0.0077, 2026: -0.0006) | sim (ECE 0.079 vs L 0.096) | nao (cacimbas 112.6 vs 111.1; malhadinha 33.5 vs 33.3) | **nao** |
| L3 | nao (BSS vs L +0.013, IC 98,33 % inf. -0.048; pior usina +0.0003) | sim (BSS +0.055, IC 95 % inf. +0.004) | nao (2025: +0.0115, 2026: -0.0085) | sim (ECE 0.068 vs L 0.096) | nao (cacimbas 115.7 vs 111.1; malhadinha 34.1 vs 33.3) | **nao** |

## Brier, BSS vs L (IC 95 %), ECE, AUC e P media / taxa observada
| escopo / competidor | dias | Brier | BSS vs L (IC 95 %) | ECE | AUC | P media / obs. |
|---|---|---|---|---|---|---|
| cacimbas / L | 650 | 0.2211 | — | 0.110 | 0.680 | 0.574 / 0.660 |
| cacimbas / L1 | 650 | 0.2233 | -0.010 (-0.024, +0.002) | 0.120 | 0.673 | 0.573 / 0.660 |
| cacimbas / L2 | 650 | 0.2160 | +0.023 (-0.008, +0.056) | 0.105 | 0.682 | 0.605 / 0.660 |
| cacimbas / L3 | 650 | 0.2160 | +0.023 (-0.030, +0.075) | 0.074 | 0.656 | 0.635 / 0.660 |
| malhadinha / L | 650 | 0.1846 | — | 0.086 | 0.768 | 0.613 / 0.682 |
| malhadinha / L1 | 650 | 0.1810 | +0.020 (-0.007, +0.045) | 0.082 | 0.776 | 0.620 / 0.682 |
| malhadinha / L2 | 650 | 0.1816 | +0.016 (-0.021, +0.053) | 0.071 | 0.771 | 0.639 / 0.682 |
| malhadinha / L3 | 650 | 0.1843 | +0.002 (-0.055, +0.054) | 0.068 | 0.753 | 0.637 / 0.682 |
| pooled / L | 1300 | 0.2028 | — | 0.096 | 0.727 | 0.594 / 0.671 |
| pooled / L1 | 1300 | 0.2021 | +0.003 (-0.010, +0.016) | 0.085 | 0.727 | 0.597 / 0.671 |
| pooled / L2 | 1300 | 0.1988 | +0.020 (-0.009, +0.050) | 0.079 | 0.729 | 0.622 / 0.671 |
| pooled / L3 | 1300 | 0.2002 | +0.013 (-0.036, +0.060) | 0.068 | 0.706 | 0.636 / 0.671 |

## Confiabilidade por decil (pooled; prob. media / freq. observada; decis de cada modelo)
| decil | L | L1 | L2 | L3 | n |
|---|---|---|---|---|---|
| 1 | 0.120 / 0.285 | 0.127 / 0.300 | 0.127 / 0.346 | 0.202 / 0.354 | 130 |
| 2 | 0.275 / 0.538 | 0.282 / 0.554 | 0.303 / 0.477 | 0.385 / 0.469 | 130 |
| 3 | 0.406 / 0.585 | 0.407 / 0.585 | 0.460 / 0.554 | 0.487 / 0.615 | 130 |
| 4 | 0.507 / 0.592 | 0.505 / 0.600 | 0.556 / 0.685 | 0.565 / 0.638 | 130 |
| 5 | 0.583 / 0.638 | 0.580 / 0.592 | 0.631 / 0.569 | 0.630 / 0.669 | 130 |
| 6 | 0.655 / 0.615 | 0.652 / 0.646 | 0.694 / 0.646 | 0.690 / 0.646 | 130 |
| 7 | 0.731 / 0.823 | 0.730 / 0.754 | 0.758 / 0.762 | 0.745 / 0.723 | 130 |
| 8 | 0.805 / 0.831 | 0.820 / 0.846 | 0.831 / 0.823 | 0.800 / 0.838 | 130 |
| 9 | 0.889 / 0.892 | 0.897 / 0.915 | 0.897 / 0.915 | 0.886 / 0.846 | 130 |
| 10 | 0.963 / 0.908 | 0.966 / 0.915 | 0.964 / 0.931 | 0.970 / 0.908 | 130 |

## Deriva por ano do dia-alvo (pooled)
| ano | dias | taxa observada | P media L | L1 | L2 | L3 |
|---|---|---|---|---|---|---|
| 2025 | 728 | 0.695 | 0.601 | 0.607 | 0.630 | 0.637 |
| 2026 | 572 | 0.640 | 0.585 | 0.584 | 0.612 | 0.635 |
