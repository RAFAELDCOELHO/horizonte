# Digest semanal das regras de abandono pré-registradas

Gerado em 2026-11-23 por `scripts/weekly_digest.py` (sobrescrito toda semana: é um relatório, não um log). **Não há veredito aqui.** O digest só aplica, mecanicamente e como escritas, as regras de abandono que cada sombra e a atualização da noite fixaram antes da primeira emissão (política de `docs/results/hypothesis_ledger.md`, itens 1 a 7: nada de veredito antes de n ≥ 90; as regras de parada são mecânicas e valem antes). Uma regra com n abaixo do seu mínimo diz "n insuficiente (N de M)" e não mostra valor. Parar a emissão é decisão do Tier 1, com o status da sombra em `config/shadow.toml` ou a série retirada de `config/night_blend.toml`. A janela de "últimos 30 dias" termina em ontem.

**1 regra(s) DISPARADA(S):** night_blend: dados: dias sem emissão válida nos últimos 30

| variante | regra | valor | limiar | n | estado | fonte (arquivo: seção) |
|---|---|---|---|---|---|---|
| ne_bias | critérios de abandono | — | — | — | sem regra pré-registrada | `docs/results/median_reliability.md`: sem seção 'Critérios de abandono' |
| ne_level | critérios de abandono | — | — | — | sem regra pré-registrada | `docs/results/conformal_level.md`: sem seção 'Critérios de abandono' |
| ne_aifs | critérios de abandono | — | — | — | sem regra pré-registrada | `docs/results/aifs_d1.md`: sem seção 'Critérios de abandono' |
| plants_cqr | critérios de abandono | — | — | — | sem regra pré-registrada | `docs/results/plants_cqr_shadow.md`: sem seção 'Critérios de abandono' |
| ne_points | critérios de abandono | — | — | — | sem regra pré-registrada | `docs/results/ne_nwp_points.md`: sem seção 'Critérios de abandono' |
| sol_points | critérios de abandono | — | — | — | sem regra pré-registrada | `docs/results/ne_solar_points.md`: sem seção 'Critérios de abandono' |
| ne_bias_hl | critérios de abandono | — | — | — | sem regra pré-registrada | `docs/results/ne_bias_hl.md`: sem seção 'Critérios de abandono' |
| ne_scale_hl | dados: dias sem emissão válida nos últimos 30 | 10,0 % (3 de 30) | > 15 % (janela de 30 dias) | 30 | ok | `docs/results/ne_scale_hl.md`: Critérios de abandono, item 1 |
| ne_scale_hl | cobertura do intervalo de 80 % | — | fora de 0,80 ± 0,06 | 30 | n insuficiente (30 de 60) | `docs/results/ne_scale_hl.md`: Critérios de abandono, item 2 |
| ne_scale_hl | acurácia: CRPS completo sobre a produção | — | skill ≤ −3 % e IC sup. < 0 | 30 | n insuficiente (30 de 60) | `docs/results/ne_scale_hl.md`: Critérios de abandono, item 3 |
| ne_scale_hl | viés trocado: P(y ≤ q50 entregue) | — | fora de [0,40; 0,60] | 30 | n insuficiente (30 de 60) | `docs/results/ne_scale_hl.md`: Critérios de abandono, item 4 |
| ne_scale_hl | instabilidade: deslocamento absoluto médio / q50 médio | — | > 8 % | 30 | n insuficiente (30 de 60) | `docs/results/ne_scale_hl.md`: Critérios de abandono, item 5 |
| ne_scale_hl | suplantada ou quebrada | — | — | — | regra não mecanizável: três condições de evento (a produção passa a usar escala constante, a receita dos itens 1 a 4 muda, o artefato fica sem refit além do limite de idade e não é recuperado em 5 dias) que não ficam gravadas no log nem em nenhum registro de estado | `docs/results/ne_scale_hl.md`: Critérios de abandono, item 6 |
| plants_cutband / cacimbas | dados: dias sem emissão válida nos últimos 30 | — | > 15 % (janela de 30 dias) | 28 | n insuficiente (28 de 30) | `docs/results/plants_cutband.md`: Critérios de abandono, item 1 |
| plants_cutband / cacimbas | cobertura do intervalo de 80 % | — | fora de 0,80 ± 0,06 | 23 | n insuficiente (23 de 60) | `docs/results/plants_cutband.md`: Critérios de abandono, item 2 |
| plants_cutband / cacimbas | acurácia: interval score de V sobre a produção | — | skill ≤ −3 % e IC sup. < 0 | 23 | n insuficiente (23 de 60) | `docs/results/plants_cutband.md`: Critérios de abandono, item 3 |
| plants_cutband / cacimbas | P(corte) vazio: dias com source = climatologia nos últimos 30 | 6 de 30 | > 15 dias | 28 | ok | `docs/results/plants_cutband.md`: Critérios de abandono, item 5 |
| plants_cutband / malhadinha | dados: dias sem emissão válida nos últimos 30 | — | > 15 % (janela de 30 dias) | 28 | n insuficiente (28 de 30) | `docs/results/plants_cutband.md`: Critérios de abandono, item 1 |
| plants_cutband / malhadinha | cobertura do intervalo de 80 % | — | fora de 0,80 ± 0,06 | 23 | n insuficiente (23 de 60) | `docs/results/plants_cutband.md`: Critérios de abandono, item 2 |
| plants_cutband / malhadinha | acurácia: interval score de V sobre a produção | — | skill ≤ −3 % e IC sup. < 0 | 23 | n insuficiente (23 de 60) | `docs/results/plants_cutband.md`: Critérios de abandono, item 3 |
| plants_cutband / malhadinha | nunca pode piorar: interval score sobre a produção | — | skill < 0 e IC sup. < 0 | 23 | n insuficiente (23 de 60) | `docs/results/plants_cutband.md`: Critérios de abandono, item 4 |
| plants_cutband / malhadinha | P(corte) vazio: dias com source = climatologia nos últimos 30 | 6 de 30 | > 15 dias | 28 | ok | `docs/results/plants_cutband.md`: Critérios de abandono, item 5 |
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
| night_blend | dados: dias sem emissão válida nos últimos 30 | 23,3 % (7 de 30) | > 15 % (janela de 30 dias) | 30 | DISPARADA | `docs/results/ons_night_blend.md`: Critérios de abandono, item 1 |
| night_blend / Cacimbas | cobertura do intervalo de 80 % | — | fora de 0,80 ± 0,06 | 24 | n insuficiente (24 de 60) | `docs/results/ons_night_blend.md`: Critérios de abandono, item 2 |
| night_blend / Cacimbas | acurácia: RMSE do q50 de C sobre P | — | skill ≤ −3 % e IC sup. < 0 | 24 | n insuficiente (24 de 60) | `docs/results/ons_night_blend.md`: Critérios de abandono, item 3 |
| night_blend / Cacimbas | viés trocado: P(y ≤ q50 entregue) | — | fora de [0,40; 0,60] | 24 | n insuficiente (24 de 60) | `docs/results/ons_night_blend.md`: Critérios de abandono, item 5 |
| night_blend / Malhadinha | cobertura do intervalo de 80 % | — | fora de 0,80 ± 0,06 | 24 | n insuficiente (24 de 60) | `docs/results/ons_night_blend.md`: Critérios de abandono, item 2 |
| night_blend / Malhadinha | acurácia: RMSE do q50 de C sobre P | — | skill ≤ −3 % e IC sup. < 0 | 24 | n insuficiente (24 de 60) | `docs/results/ons_night_blend.md`: Critérios de abandono, item 3 |
| night_blend / Malhadinha | viés trocado: P(y ≤ q50 entregue) | — | fora de [0,40; 0,60] | 24 | n insuficiente (24 de 60) | `docs/results/ons_night_blend.md`: Critérios de abandono, item 5 |
| night_blend / Malhadinha | nunca pode piorar: IC sup. do ganho de C sobre P | — | RMSE ou CRPS: IC sup. < 0 | 24 | n insuficiente (24 de 30) | `docs/results/ons_night_blend.md`: Critérios de abandono, item 4 |
| night_blend / NE eólica | cobertura do intervalo de 80 % | — | fora de 0,80 ± 0,06 | 24 | n insuficiente (24 de 60) | `docs/results/ons_night_blend.md`: Critérios de abandono, item 2 |
| night_blend / NE eólica | acurácia: RMSE do q50 de C sobre P | — | skill ≤ −3 % e IC sup. < 0 | 24 | n insuficiente (24 de 60) | `docs/results/ons_night_blend.md`: Critérios de abandono, item 3 |
| night_blend / NE eólica | viés trocado: P(y ≤ q50 entregue) | — | fora de [0,40; 0,60] | 24 | n insuficiente (24 de 60) | `docs/results/ons_night_blend.md`: Critérios de abandono, item 5 |
| night_blend / NE solar | cobertura do intervalo de 80 % | — | fora de 0,80 ± 0,06 | 24 | n insuficiente (24 de 60) | `docs/results/ons_night_blend.md`: Critérios de abandono, item 2 |
| night_blend / NE solar | acurácia: RMSE do q50 de C sobre P | — | skill ≤ −3 % e IC sup. < 0 | 24 | n insuficiente (24 de 60) | `docs/results/ons_night_blend.md`: Critérios de abandono, item 3 |
| night_blend / NE solar | viés trocado: P(y ≤ q50 entregue) | — | fora de [0,40; 0,60] | 24 | n insuficiente (24 de 60) | `docs/results/ons_night_blend.md`: Critérios de abandono, item 5 |
| night_blend / NE eólica | mapeamento do NE: média(G ao vivo) / média(y), 30 dias | — | fora de [0,85; 1,15] | 24 | n insuficiente (24 de 30) | `docs/results/ons_night_blend.md`: Critérios de abandono, item 6 |
| night_blend / NE solar | mapeamento do NE: média(G ao vivo) / média(y), 30 dias | — | fora de [0,85; 1,15] | 24 | n insuficiente (24 de 30) | `docs/results/ons_night_blend.md`: Critérios de abandono, item 6 |
| night_blend | suplantada ou quebrada | — | — | — | regra não mecanizável: a receita de P mudar, o formato do arquivo do ONS mudar ou a cópia ao vivo sumir sem recuperação em 5 dias são eventos de código e de fonte que nenhum log registra | `docs/results/ons_night_blend.md`: Critérios de abandono, item 7 |
| night_blend | vazamento do histórico consolidado (ao vivo × consolidado) | sem rótulo | ≥ 30 dias de sobreposição | 0 | n insuficiente (0 de 30) | `docs/results/ons_night_blend.md`: Dados históricos, o risco de vazamento e como medi-lo |

## Regras não mecanizáveis

- ne_scale_hl, suplantada ou quebrada (`docs/results/ne_scale_hl.md`: Critérios de abandono, item 6): três condições de evento (a produção passa a usar escala constante, a receita dos itens 1 a 4 muda, o artefato fica sem refit além do limite de idade e não é recuperado em 5 dias) que não ficam gravadas no log nem em nenhum registro de estado
- plants_cutband, P(corte) mudado: regra de emissão da H18 (`docs/results/plants_cutband.md`: Critérios de abandono, item 5): a regra de emissão (`curtailment_risk.py --stage issue`) não tem uma constante gravada a comparar
- plants_cutband, suplantada ou quebrada: receita e refit (`docs/results/plants_cutband.md`: Critérios de abandono, item 6): duas condições de evento (a receita dos itens 1 a 6 muda; o artefato fica sem refit além do limite de idade e não é recuperado em 5 dias) que não ficam gravadas no log nem em nenhum registro de estado
- ne_ens, critérios de abandono (`docs/results/ne_ifs_ens.md`: sem seção 'Critérios de abandono'): o doc ganhou 'Critérios de abandono' e o digest ainda não a implementa
- night_blend, suplantada ou quebrada (`docs/results/ons_night_blend.md`: Critérios de abandono, item 7): a receita de P mudar, o formato do arquivo do ONS mudar ou a cópia ao vivo sumir sem recuperação em 5 dias são eventos de código e de fonte que nenhum log registra

## Vazamento do histórico consolidado (números do estágio leak, sem refetch)

Sobreposição ao vivo × consolidado: **0 de 30 dias**; nenhum rótulo antes de 30.

Números do estágio leak indisponíveis: ImportError: `Import tabulate` failed.  Use pip or conda to install the tabulate package.
