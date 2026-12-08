# Despacho D+1 — UTE Pampa Sul (carvão, RS, 345 MW, submercado S)

**Veredito: o modelo NÃO é útil** — o ganho sobre o melhor baseline (persistência) tem IC que inclui 0 ou é negativo (-7,0% [-19,3%, +2,0%]). O produto publica **persistência**, rotulada como tal.

Emissão no dia D às 13:15 BRT para o dia D+1. Alvo: despachada = alguma hora com
geração acima de 1% da capacidade (3,45 MW). Backtest diário, janela expansiva
(refit a cada dia só com rótulos já publicados), 2025-06-01 a 2026-10-15,
501 dias, taxa base de dias despachados 79,2%.

## O que é conhecível na emissão (sem vazamento)
- Geração ONS (`geracao-usina-2`): o arquivo mensal é reescrito ~12:07 BRT com D-1
  completo (conferido em 14/10 às 12:08 BRT: o arquivo já trazia 13/10 23:00). Último
  dia usado = D-1,
  logo a "persistência" aqui é despachada em D-1 → despachada em D+1 (defasagem 2 dias).
- PLD horário do submercado S (CCEE): o PLD de D+1 sai depois da emissão (o cache de
  13/10 19:28 não tinha 14/10); o de D é conhecido, mas o cache é atualizado à mão.
  Uso conservador: só até D-1. Se o cache não chega a D-1, o produto cai para o
  baseline.
- Dataset ONS `geracao-termica-despacho-2` (motivo do despacho): publicado em lote
  ≥ 20 h depois da hora (campo `din_publicacao`, medido em out/2026) — não serve para
  prever D+1; não usado. CVU: dataset ONS `cvu-usitermica` (semanal PMO, Pampa Sul
  R$ 101,20 → 105,94/MWh em 2025-26), conhecido com antecedência.
- Teste que adultera os dados de D e D+1 e exige previsão idêntica:
  `tests/data/test_thermal_dispatch_model.py`.

## Critério (declarado antes de rodar)
útil = skill de Brier do modelo contra o MELHOR baseline (taxa do mês ou persistência calibrada) com IC 95% inteiro acima de 0. Nada foi ajustado no período de teste (C=0,3 e as 12 features
foram fixados antes). IC 95% por bootstrap em blocos de 7 dias.

## Resultado
| método | Brier | skill vs taxa do mês | skill vs persistência (0/1) | skill vs persistência calibrada |
|---|---|---|---|---|
| modelo logístico | 0,0866 | +37,8% [+20,1%, +52,1%] | +5,6% [-11,5%, +17,7%] | -7,0% [-19,3%, +2,0%] |
| taxa do mês | 0,1393 | | | |
| persistência calibrada | 0,0810 | | | |
| persistência 0/1 | 0,0918 | | | |

Melhor baseline: **persistência** (Brier 0,0810).
Skill do modelo contra ele: -7,0% [-19,3%, +2,0%].
O ganho sobre a taxa do mês vem de o despacho ser um regime persistente (dias
seguidos ligada ou desligada), que a persistência já captura sozinha.

## Confiabilidade (método publicado: persistência)
| faixa prevista | prob. média prevista | frequência observada | n |
|---|---|---|---|
| 0-20% | 0,18 | 0,35 | 17 |
| 20-40% | 0,23 | 0,19 | 85 |
| 80-100% | 0,95 | 0,94 | 399 |

Modelo (referência):

| faixa prevista | prob. média prevista | frequência observada | n |
|---|---|---|---|
| 0-20% | 0,13 | 0,23 | 44 |
| 20-40% | 0,30 | 0,26 | 35 |
| 40-60% | 0,48 | 0,14 | 22 |
| 60-80% | 0,65 | 0,67 | 3 |
| 80-100% | 0,95 | 0,94 | 397 |

## MWh esperado
MWh esperado = P(despacho) × média dos últimos 30 dias despachados.
MAE em 501 dias:

| estimador | MAE (MWh/dia) |
|---|---|
| esperado | 1429 |
| persistência (MWh de D-1) | 872 |
| média 30 dias | 2512 |

O MWh esperado NÃO bate os baselines: `expected_mwh` sai como null.

## Limites
- Só ~501 dias de teste e 1 usina: os IC são largos; o resultado pode
  mudar com mais história (re-rodar o evaluate).
- O despacho de carvão depende de ordem de mérito, inflexibilidade, segurança
  energética e restrições elétricas; só a primeira é aproximada por PLD vs CVU.
- Os rótulos do ONS podem ser reprocessados (versão consolidada, não a 1ª publicação).
