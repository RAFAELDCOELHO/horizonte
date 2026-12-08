# Digest semanal das regras de abandono pré-registradas

Gerado em 2026-11-30 por `scripts/weekly_digest.py` (sobrescrito toda semana: é um relatório, não um log). **Não há veredito aqui.** O digest só aplica, mecanicamente e como escritas, as regras de abandono que cada sombra e a atualização da noite fixaram antes da primeira emissão (política de `docs/results/hypothesis_ledger.md`, itens 1 a 7: nada de veredito antes de n ≥ 90; as regras de parada são mecânicas e valem antes). Uma regra com n abaixo do seu mínimo diz "n insuficiente (N de M)" e não mostra valor. Parar a emissão é decisão do Tier 1, com o status da sombra em `config/shadow.toml` ou a série retirada de `config/night_blend.toml`. A janela de "últimos 30 dias" termina em ontem.

**2 regra(s) DISPARADA(S):** plants_cutband / cacimbas: dados: dias sem emissão válida nos últimos 30; plants_cutband / malhadinha: dados: dias sem emissão válida nos últimos 30

| variante | regra | valor | limiar | n | estado | fonte (arquivo: seção) |
|---|---|---|---|---|---|---|
| ne_bias | critérios de abandono | — | — | — | sem regra pré-registrada | `docs/results/median_reliability.md`: sem seção 'Critérios de abandono' |
| ne_level | critérios de abandono | — | — | — | sem regra pré-registrada | `docs/results/conformal_level.md`: sem seção 'Critérios de abandono' |
| ne_aifs | critérios de abandono | — | — | — | sem regra pré-registrada | `docs/results/aifs_d1.md`: sem seção 'Critérios de abandono' |
| plants_cqr | critérios de abandono | — | — | — | sem regra pré-registrada | `docs/results/plants_cqr_shadow.md`: sem seção 'Critérios de abandono' |
| ne_points | critérios de abandono | — | — | — | sem regra pré-registrada | `docs/results/ne_nwp_points.md`: sem seção 'Critérios de abandono' |
| sol_points | critérios de abandono | — | — | — | sem regra pré-registrada | `docs/results/ne_solar_points.md`: sem seção 'Critérios de abandono' |
| ne_bias_hl | critérios de abandono | — | — | — | sem regra pré-registrada | `docs/results/ne_bias_hl.md`: sem seção 'Critérios de abandono' |
| ne_scale_hl | dados: dias sem emissão válida nos últimos 30 | 6,7 % (2 de 30) | > 15 % (janela de 30 dias) | 30 | ok | `docs/results/ne_scale_hl.md`: Critérios de abandono, item 1 |
| ne_scale_hl | cobertura do intervalo de 80 % | — | fora de 0,80 ± 0,06 | 36 | n insuficiente (36 de 60) | `docs/results/ne_scale_hl.md`: Critérios de abandono, item 2 |
| ne_scale_hl | acurácia: CRPS completo sobre a produção | — | skill ≤ −3 % e IC sup. < 0 | 36 | n insuficiente (36 de 60) | `docs/results/ne_scale_hl.md`: Critérios de abandono, item 3 |
| ne_scale_hl | viés trocado: P(y ≤ q50 entregue) | — | fora de [0,40; 0,60] | 36 | n insuficiente (36 de 60) | `docs/results/ne_scale_hl.md`: Critérios de abandono, item 4 |
| ne_scale_hl | instabilidade: deslocamento absoluto médio / q50 médio | — | > 8 % | 36 | n insuficiente (36 de 60) | `docs/results/ne_scale_hl.md`: Critérios de abandono, item 5 |
| ne_scale_hl | suplantada ou quebrada | — | — | — | regra não mecanizável: três condições de evento (a produção passa a usar escala constante, a receita dos itens 1 a 4 muda, o artefato fica sem refit além do limite de idade e não é recuperado em 5 dias) que não ficam gravadas no log nem em nenhum registro de estado | `docs/results/ne_scale_hl.md`: Critérios de abandono, item 6 |
| plants_cutband / cacimbas | dados: dias sem emissão válida nos últimos 30 | 16,7 % (5 de 30) | > 15 % (janela de 30 dias) | 30 | DISPARADA | `docs/results/plants_cutband.md`: Critérios de abandono, item 1 |
| plants_cutband / cacimbas | cobertura do intervalo de 80 % | — | fora de 0,80 ± 0,06 | 29 | n insuficiente (29 de 60) | `docs/results/plants_cutband.md`: Critérios de abandono, item 2 |
| plants_cutband / cacimbas | acurácia: interval score de V sobre a produção | — | skill ≤ −3 % e IC sup. < 0 | 29 | n insuficiente (29 de 60) | `docs/results/plants_cutband.md`: Critérios de abandono, item 3 |
| plants_cutband / cacimbas | P(corte) vazio: dias com source = climatologia nos últimos 30 | 6 de 30 | > 15 dias | 30 | ok | `docs/results/plants_cutband.md`: Critérios de abandono, item 5 |
| plants_cutband / malhadinha | dados: dias sem emissão válida nos últimos 30 | 16,7 % (5 de 30) | > 15 % (janela de 30 dias) | 30 | DISPARADA | `docs/results/plants_cutband.md`: Critérios de abandono, item 1 |
| plants_cutband / malhadinha | cobertura do intervalo de 80 % | — | fora de 0,80 ± 0,06 | 29 | n insuficiente (29 de 60) | `docs/results/plants_cutband.md`: Critérios de abandono, item 2 |
| plants_cutband / malhadinha | acurácia: interval score de V sobre a produção | — | skill ≤ −3 % e IC sup. < 0 | 29 | n insuficiente (29 de 60) | `docs/results/plants_cutband.md`: Critérios de abandono, item 3 |
| plants_cutband / malhadinha | nunca pode piorar: interval score sobre a produção | — | skill < 0 e IC sup. < 0 | 29 | n insuficiente (29 de 60) | `docs/results/plants_cutband.md`: Critérios de abandono, item 4 |
| plants_cutband / malhadinha | P(corte) vazio: dias com source = climatologia nos últimos 30 | 6 de 30 | > 15 dias | 30 | ok | `docs/results/plants_cutband.md`: Critérios de abandono, item 5 |
| plants_cutband | P(corte) mudado: THRESHOLD_FRAC da H18 | igual ao pré-registro | ≠ pré-registro | — | ok | `docs/results/plants_cutband.md`: Critérios de abandono, item 5 |
| plants_cutband | P(corte) mudado: FEATURES da H18 | igual ao pré-registro | ≠ pré-registro | — | ok | `docs/results/plants_cutband.md`: Critérios de abandono, item 5 |
| plants_cutband | P(corte) mudado: regra de emissão da H18 | — | — | — | regra não mecanizável: a regra de emissão (`curtailment_risk.py --stage issue`) não tem uma constante gravada a comparar | `docs/results/plants_cutband.md`: Critérios de abandono, item 5 |
| plants_cutband | suplantada: calibrador de produção das usinas | igual ao pré-registro | ≠ pré-registro | — | ok | `docs/results/plants_cutband.md`: Critérios de abandono, item 6 |
| plants_cutband | suplantada ou quebrada: receita e refit | — | — | — | regra não mecanizável: duas condições de evento (a receita dos itens 1 a 6 muda; o artefato fica sem refit além do limite de idade e não é recuperado em 5 dias) que não ficam gravadas no log nem em nenhum registro de estado | `docs/results/plants_cutband.md`: Critérios de abandono, item 6 |
| ne_ens | critérios de abandono | — | — | — | regra não mecanizável: o doc ganhou 'Critérios de abandono' e o digest ainda não a implementa | `docs/results/ne_ifs_ens.md`: sem seção 'Critérios de abandono' |
| ne_ens_mos | critérios de abandono | — | — | — | sem regra pré-registrada | `docs/results/ne_ens_members.md`: sem seção 'Critérios de abandono' |
| ne_points_reg_bag | critérios de abandono | — | — | — | sem regra pré-registrada | `docs/results/ne_points_reg_bag.md`: sem seção 'Critérios de abandono' |
| sol_per_nwp | critérios de abandono | — | — | — | sem regra pré-registrada | `docs/results/ne_per_nwp.md`: sem seção 'Critérios de abandono' |
| ne_chronos_c9 | critérios de abandono | — | — | — | sem regra pré-registrada | `docs/results/ne_chronos_shadow.md`: sem seção 'Critérios de abandono' |
| ne_c9_a_blend | critérios de abandono | — | — | — | sem regra pré-registrada | `docs/results/ne_c9_a_blend_shadow.md`: sem seção 'Critérios de abandono' |
| plan_cut_state | critérios de abandono | — | — | — | regra não mecanizável: o doc ganhou 'Critérios de abandono' e o digest ainda não a implementa | `docs/results/plan_cut_state.md`: sem seção 'Critérios de abandono' |
| ne_wind_combo | critérios de abandono | — | — | — | regra não mecanizável: o doc ganhou 'Critérios de abandono' e o digest ainda não a implementa | `docs/results/ne_wind_combo.md`: sem seção 'Critérios de abandono' |
| night_blend | reemissão | — | — | — | parada em 2026-11-23 (abandonada; os logs ficam) | `docs/results/ons_night_blend.md`: Critérios de abandono |

## Regras não mecanizáveis

- ne_scale_hl, suplantada ou quebrada (`docs/results/ne_scale_hl.md`: Critérios de abandono, item 6): três condições de evento (a produção passa a usar escala constante, a receita dos itens 1 a 4 muda, o artefato fica sem refit além do limite de idade e não é recuperado em 5 dias) que não ficam gravadas no log nem em nenhum registro de estado
- plants_cutband, P(corte) mudado: regra de emissão da H18 (`docs/results/plants_cutband.md`: Critérios de abandono, item 5): a regra de emissão (`curtailment_risk.py --stage issue`) não tem uma constante gravada a comparar
- plants_cutband, suplantada ou quebrada: receita e refit (`docs/results/plants_cutband.md`: Critérios de abandono, item 6): duas condições de evento (a receita dos itens 1 a 6 muda; o artefato fica sem refit além do limite de idade e não é recuperado em 5 dias) que não ficam gravadas no log nem em nenhum registro de estado
- ne_ens, critérios de abandono (`docs/results/ne_ifs_ens.md`: sem seção 'Critérios de abandono'): o doc ganhou 'Critérios de abandono' e o digest ainda não a implementa
- plan_cut_state, critérios de abandono (`docs/results/plan_cut_state.md`: sem seção 'Critérios de abandono'): o doc ganhou 'Critérios de abandono' e o digest ainda não a implementa
- ne_wind_combo, critérios de abandono (`docs/results/ne_wind_combo.md`: sem seção 'Critérios de abandono'): o doc ganhou 'Critérios de abandono' e o digest ainda não a implementa
