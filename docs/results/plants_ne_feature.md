# Eólicas das usinas: a previsão da eólica do NE da mesma emissão como feature (H114)

## Pré-registro

Escrito em 2026-10-25 **antes** de qualquer código de estudo e de qualquer número desta hipótese. Antes do congelamento só se fez leitura de código e de documentos: `docs/results/plants_cut.md` (H110, com o resultado), `docs/results/plants_points.md` (H106, com o resultado), as linhas H86, H99, H106 e H110 do ledger, `scripts/experiments/plants_points.py`, `plants_ens_mos.py` (`deliver`, `score`), `plants_obs_wind.py` (`walk_forward`, `reproduces_caches`), `sol_twostage.placebo_days`, `standard_metrics.siga_capacity` e `tests/experiments/test_plants_points.py`; do cache `data/processed/operational_d1_preds_eol_b_mnwp.parquet` só se leu o inventário (colunas, chaves, dias de emissão 2024-10-01..2026-10-11, 24 horas por dia salvo 8 dias de abril de 2026 com 9 a 21 horas, `target_time` em UTC−3 com a hora local igual a `hour`, sha256 `8e85fe1969fc…b38ac75`), nenhum erro nem métrica dele. Nenhuma coluna do NE foi posta no quadro das usinas, nenhum modelo foi ajustado e nenhum número de nenhum braço abaixo existe. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo, com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** com a linha do ledger (item 7), antes do código. Regra do sha256 do texto: da linha `## Pré-registro` até a linha anterior à primeira linha que começa por `## Resultado` ou por `## Desvio do pré-registro` (ou o fim do arquivo), sem as quebras de linha finais (`algo_gate.prereg_sha`).

O estudo tem uma só parte, **H114a**, retrospectiva e de desenvolvimento, que decide só se a variante vira **candidata a sombra** na Cacimbas. Este estudo não declara nada.

### Origem da hipótese, e o que ela já viu

- Ideia **I10** da varredura de 2026-10-23: a eólica agregada do NE é mais previsível que a de uma usina (skill 0,384 contra 0,322 da Cacimbas, números da varredura, não refeitos aqui) e a sua previsão resume o estado sinótico regional que o NWP de três pontos da receita das usinas vê mal.
- **H106** (`plants_points.md`): 9 índices regionais de vento a 100 m no LightGBM das usinas não ajudaram (Q contra P −0,05 %; o LightGBM sozinho +0,31 % [−0,06; +0,80]); as usinas ficam fora das 3 regiões dos índices. A previsão do NE é outra coisa: já é potência, com a curva de potência e o viés do agregado aprendidos.
- **Diluição (H86, H99, H106, H110):** colunas que entram só no LightGBM chegam a ~0,2 do efeito na saída entregue (mistura 0,2 × LightGBM + 0,8 × membros); escolher o peso da mistura com dados persegue ruído (H99: w = 0,9 numa janela fixa; H106: mês a mês, o peso sozinho piorou, −0,09 %); uma etapa depois da mistura acrescentou ruído (H110: −2,59 %, e a Malhadinha −3,75 %).

Consequência, declarada antes: o período foi usado por muitos estudos das usinas; o portão G114 é **necessário, nunca suficiente**.

### Como a diluição é tratada (decidido aqui, antes de qualquer número)

As três colunas do NE entram **só no LightGBM** da receita das usinas, e a saída **entregue** com a mistura de produção **inalterada** (w = 0,8, membros AnEn, N-HiTS e TFT do cache de produção, viés de 14 dias, calibrador `mondrian_median_aci`) é a **primária**. Nenhum peso é escolhido com dados e não há etapa depois da mistura (as lições das H99, H106 e H110). Aceita-se o custo: se o LightGBM ganha g, a saída entregue ganha da ordem de 0,2 g, e o portão pode falhar por falta de poder mesmo com um efeito real no LightGBM. O LightGBM sozinho (N_L contra P_L, e contra Np_L) é **descritivo**: mede o teto e a diluição, não decide.

### Hipótese

Na Cacimbas, pôr no LightGBM da receita das usinas a previsão da eólica do NE da **mesma emissão** (D 13:00) para a **mesma hora-alvo** (q0.1, q0.5 e q0.9 do NE divididos pela capacidade eólica do NE) reduz o CRPS completo da previsão entregue da D+1 contra a produção; o ganho vem da previsão do NE do próprio dia (placebo de outro dia do mesmo mês) e a Malhadinha não piora.

### Séries

`cacimbas` (usina prioritária; **única célula decisiva**, m = 1, IC de 95 %, os dois ICs do portão ao mesmo tempo, interseção-união) e `malhadinha` (**controle**: nunca pode piorar). Emissão em D 13:00 BRT, alvo D+1 00 a 23 h, tudo em UTC−3.

### Dados e colunas

- **Previsão do NE:** `data/processed/operational_d1_preds_eol_b_mnwp.parquet`, as quantis cruas do LightGBM de produção da eólica do NE (receita `eol_b_mnwp`), walk-forward com refit mensal (o modelo do mês M treinado com alvos ≤ `obs_cutoff(M)`), logo fora da amostra; dias de emissão 2024-10-01..2026-10-11. **Nunca o realizado do NE.** O sha256 do arquivo vai para o resultado.
- **Normalização:** C_NE(D) = capacidade eólica do NE em operação no dia de emissão D pela curva ANEEL SIGA (`standard_metrics.siga_capacity` sobre `data/operational/aneel_siga_ne.parquet`, retrato de 2026-10-01, degrau pela data de operação comercial). Colunas: `ne_q10`, `ne_q50`, `ne_q90` = q0.1, q0.5, q0.9 do NE / C_NE(D).
- **Junção:** por (dia de emissão, hora); a `target_time` da linha do NE tem de ser a da linha da usina (senão o estudo para). Hora ou dia sem linha no NE → NaN (o LightGBM trata NaN nativamente): as linhas de treino de 2024-03-01..2024-09-30 (o cache começa em 2024-10-01), as horas que faltam em 8 dias de abril de 2026 e o dia de emissão 2026-10-12 (o cache acaba em 2026-10-11). Limite: ≤ 3 % de NaN nas linhas pontuadas, senão o estudo para.
- **Ponto no tempo:** a coluna de D vem só da linha do NE do mesmo dia de emissão D, cuja previsão usa dados até D−1 23:00 e o NWP disponível às 13:00 de D (a mesma emissão; em serviço a previsão do NE sai no mesmo processo, antes das usinas: a ordem no pipeline fica fora deste estudo).
- **Circularidade, declarada:** a Cacimbas e a Malhadinha fazem parte do alvo do NE, mas a coluna é a **previsão** do NE, não o realizado; o modelo do NE do mês M viu o realizado do NE (com as usinas) só até `obs_cutoff(M)`, o mesmo conjunto de informação que o LightGBM das usinas já tem do seu próprio passado.
- **Receita do NE:** a de hoje aplicada em retrospecto (em 2025 a produção do NE era outra receita); vale para todos os braços e é a mesma ressalva de todos os estudos retrospectivos.
- **Quadro, membros, receita e calibrador:** os de produção das usinas (`plants_obs_wind.production_frame`, `cached_members`, que recusa treinar; `plants_d1.recipe`; `plants_ens_mos.deliver` com w = 0,8), como na H106. Nada é baixado; a rede é recusada (`plants_ifs_ens.offline`, `NEML_NWP_OFFLINE=1`).

### Braços (por usina)

- **P** = produção exata (LightGBM de produção, w = 0,8). Tem de reproduzir os caches de produção (`plants_obs_wind.reproduces_caches`), senão o estudo para.
- **N** (primário) = P + `ne_q10`, `ne_q50`, `ne_q90` no LightGBM (mesma walk-forward: refit mensal, `WIND_PARAMS`, parada antecipada da receita, treino desde 2024-03-01), mistura de produção w = 0,8.
- **Np** (placebo) = N com as 3 colunas de cada dia de emissão tiradas de **outro dia de emissão do mesmo mês**, mesma hora (`sol_twostage.placebo_days`, semente 0, uma permutação para as 3 colunas e as 24 horas), mistura w = 0,8.
- **Descritivos:** P_L, N_L e Np_L (o LightGBM sozinho, com viés de 14 dias e calibrador, sem a mistura).

### H114a: retrospectiva (desenvolvimento, sem veredito)

#### Janela, linhas e métricas

Dias de emissão **2025-01-01..2026-10-12**; linhas pontuadas: `pit_recal.scored_rows` sobre todos os braços entregues (realizado, grade densa de 99 níveis e intervalo entregue finitos em todos), como na H106.

- **Primária:** ganho relativo do **CRPS completo** da saída entregue de N contra P na Cacimbas, IC 95 % de bloco móvel de 7 dias (`algo_gate.block_skill_ci`, 1000 sorteios, semente 0).
- **Secundárias:** N contra Np; o RMSE da mediana da grade densa; por ano; cobertura do intervalo entregue de 80 %; P(y ≤ q50); desvio máximo do PIT de 10 classes.
- **Descritivas (não decidem):** Np contra P; N_L contra P_L e contra Np_L; a importância das 3 colunas no último ajuste de N; a fração de NaN; NMAE e NRMSE em % da capacidade de P, N, Np e do ONS `prev`/`prog` (`standard_metrics.plant_ons`, `score`), em todas as horas, com corte e sem corte (corte do ONS > 1 % da capacidade, estratificação depois do fato), com as diferenças N − P, N − prev, N − prog e P − prog.

#### Portão G114 (vira candidata a sombra?)

Calculado por `scripts/experiments/plants_ne_feature.py --stage describe`, a criar depois do commit deste registro. Vale se, ao mesmo tempo:

1. **CRPS completo (Cacimbas):** ganho de N contra P com limite inferior do IC 95 % > 0;
2. **Placebo (Cacimbas):** ganho de CRPS completo de N contra Np com limite inferior do IC 95 % > 0;
3. **2026, item 6 da política (Cacimbas):** estimativa pontual do ganho de CRPS completo de N contra P em 2026-01-01..2026-10-12 ≥ 0;
4. **RMSE (Cacimbas):** ganho pontual do RMSE da mediana de N contra P ≥ 0;
5. **Calibração (Cacimbas):** cobertura do intervalo entregue de 80 % de N em **0,80 ± 0,03**;
6. **Controle (Malhadinha), nunca piorar:** N da Malhadinha contra a P da Malhadinha, em CRPS completo **e** em RMSE da mediana: estimativa pontual ≥ 0 **e** limite inferior do IC 95 % ≥ −0,5 %;
7. **Igualdade e insumo:** P reproduz os caches de produção nas duas usinas, toda linha do NE juntada tem a `target_time` da linha da usina, e cada coluna do NE tem ≤ 3 % de NaN nas linhas pontuadas.

Se G114 vale, a variante N é **candidata a sombra** `plants_ne` na Cacimbas (rótulo máximo; nada é declarado por este estudo; declarar exige a previsão do NE da mesma emissão disponível antes das usinas no pipeline). Se não vale, fica **descritiva**.

### Vazamento: testes exigidos antes de qualquer número

Todos vistos primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_plants_ne_feature.py`, em mundos sintéticos:

1. **As colunas do NE são as da mesma emissão, à mão.** `ne_q50` de (D, h) é o q0.5 do NE da linha (D, h) dividido pela capacidade SIGA de D; mudar as linhas do NE de outros dias de emissão não muda as de D; uma junção que lê o dia de emissão D+1 (ou D−1) é apanhada; uma linha do NE com outra `target_time` faz o estudo parar.
2. **Envenenamento do futuro, tolerância zero.** Corromper o realizado posterior a `obs_cutoff(D)`, o NWP e as colunas do NE dos dias de emissão > D deixa os quantis de N (crus, entregues, intervalo e grade densa) de todos os dias de emissão ≤ D idênticos; corromper a partir de D−2 os muda.
3. **Controle vermelho permanente:** uma walk-forward que treina com os alvos do próprio mês é apanhada pelo item 2.
4. **O placebo** move só as 3 colunas do NE, por dias inteiros do mesmo mês.
5. **A produção fica intacta:** P é a walk-forward de produção das usinas bit a bit; nenhum ajuste vê um alvo do mês pontuado; o ajuste de N tem as 3 colunas.
6. **O portão** vale só quando todos os itens valem.

### Família de Holm (política do ledger, item 6)

A incumbente equivalente é a **produção** das usinas. N só entraria na família de promoção se G114 valesse **e** vencesse P no recorte 2026-01-01..2026-10-12, na Cacimbas, com IC 95 % > 0 em CRPS completo **e** em RMSE da mediana. Relatado, não declarado.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12, inclusive o G114; os descritivos; qualquer variante derivada depois de ver o resultado (outras colunas do NE, a previsão entregue do NE no lugar da crua, outra normalização, outro peso da mistura, as colunas nos membros neurais, uma etapa depois da mistura, a solar): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda `src/`, `scripts/plants_d1.py`, a emissão, a receita, a mistura, o calibrador nem a faixa servida das usinas, nem `config/`. Não declara sombra. Não baixa dado nem acessa a rede. Não reajusta nada depois de ver resultado.

### Como rodar (a criar depois do commit deste registro)

```
NEML_NWP_OFFLINE=1 OMP_NUM_THREADS=3 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 python scripts/experiments/plants_ne_feature.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/plants_ne_feature.py --stage describe` em 2026-10-25. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a variante vira candidata a sombra (portão G114), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do pré-registro (`tests/experiments/test_plants_ne_feature.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número.

Insumos: a previsão crua da eólica do NE `data/processed/operational_d1_preds_eol_b_mnwp.parquet` (sha256 `8e85fe1969fc8e5e3c105cf414318e156466a3e08628092253ce34e83b38ac75`, dias de emissão 2024-10-01..2026-10-11), a capacidade eólica do NE da ANEEL SIGA (`data/operational/aneel_siga_ne.parquet`, 29823 a 32605 MW nos dias de emissão do cache), o quadro de produção das usinas (`plants_obs_wind.production_frame`), os membros do cache de produção (`plants_obs_wind.cached_members`), o calibrador `mondrian_median_aci` e o cache do ONS de `ons_compare` (métricas padrão). Versões: pandas 3.0.6, numpy 2.5.4, lightgbm 4.7.0. Load médio no início e no fim: [[6.17, 5.24, 4.51], [2.71, 3.07, 3.77]].

### Verificações

- Cacimbas: 15438 horas pontuadas em 647 dias, as mesmas em todos os braços; P contra os caches de produção → reproduz ({"lgbm": {"rows": 17646, "missing": 0, "max_abs": 0.0}, "seed": {"rows": 17646, "missing": 0, "max_abs": 0.0}}); `target_time` das linhas do NE juntadas = a da usina; NaN das colunas do NE nas linhas pontuadas: {"ne_q10": 0.16, "ne_q50": 0.16, "ne_q90": 0.16} %.
- Malhadinha: 15438 horas pontuadas em 647 dias, as mesmas em todos os braços; P contra os caches de produção → reproduz ({"lgbm": {"rows": 17646, "missing": 0, "max_abs": 0.0}, "seed": {"rows": 17646, "missing": 0, "max_abs": 0.0}}); `target_time` das linhas do NE juntadas = a da usina; NaN das colunas do NE nas linhas pontuadas: {"ne_q10": 0.16, "ne_q50": 0.16, "ne_q90": 0.16} %.

**Cacimbas** (saída entregue; CRPS completo e RMSE da mediana da grade em MW)

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|
| P | 9.693 | 17.603 | 0.523 | 0.799 | 43.3 | 0.0292 |
| N | 9.690 | 17.595 | 0.523 | 0.800 | 43.2 | 0.0291 |
| Np | 9.700 | 17.609 | 0.523 | 0.800 | 43.3 | 0.0296 |
| P_L | 9.928 | 18.007 | 0.512 | 0.800 | 43.8 | 0.0253 |
| N_L | 9.909 | 17.957 | 0.514 | 0.800 | 43.9 | 0.0263 |
| Np_L | 9.950 | 18.018 | 0.515 | 0.801 | 44.2 | 0.0275 |

| comparação | CRPS | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2026 |
|---|---|---|---|---|---|
| N vs P | +0.03 % [-0.04; +0.11] | +0.06 % [-0.03; +0.14] | -0.01 % [-0.12; +0.11] | +0.04 % [-0.02; +0.11] | -0.03 % [-0.15; +0.08] |
| N vs Np | +0.10 % [+0.01; +0.19] | +0.10 % [-0.01; +0.22] | +0.08 % [-0.05; +0.24] | +0.08 % [+0.00; +0.16] | +0.06 % [-0.07; +0.20] |
| Np vs P | -0.07 % [-0.14; -0.00] | -0.05 % [-0.15; +0.06] | -0.10 % [-0.15; -0.02] | -0.04 % [-0.10; +0.03] | -0.09 % [-0.15; -0.02] |
| N_L vs P_L | +0.19 % [-0.10; +0.50] | +0.43 % [+0.07; +0.83] | -0.16 % [-0.64; +0.24] | +0.27 % [-0.01; +0.64] | -0.16 % [-0.69; +0.27] |
| N_L vs Np_L | +0.41 % [+0.04; +0.81] | +0.41 % [-0.14; +0.98] | +0.41 % [-0.20; +0.91] | +0.34 % [-0.01; +0.73] | +0.28 % [-0.32; +0.78] |

Importância (ganho) no último ajuste de N (33 colunas): `ne_q10` 1.9 % (posição 13), `ne_q50` 2.0 % (posição 12), `ne_q90` 1.4 % (posição 16).

Métricas padrão, Cacimbas (q50 = mediana da grade entregue; capacidade 86.1 MW; IC de bloco de 7 dias):

*todas as horas*

15390 horas em 645 dias.

| método | NMAE % cap. | NRMSE % cap. |
|---|---|---|
| P | 15.98 [15.45; 16.56] | 20.44 [19.82; 21.16] |
| N | 15.97 [15.44; 16.55] | 20.43 [19.81; 21.15] |
| Np | 15.99 [15.46; 16.57] | 20.44 [19.83; 21.17] |
| prev | 17.33 [16.62; 18.15] | 22.88 [21.90; 23.94] |
| prog | 16.44 [15.81; 17.16] | 21.76 [20.98; 22.66] |
| N − P (pp) | -0.01 [-0.02; +0.00] | -0.01 [-0.02; +0.00] |
| N − prev (pp) | -1.36 [-1.81; -0.90] | -2.45 [-3.10; -1.85] |
| N − prog (pp) | -0.46 [-0.83; -0.07] | -1.33 [-1.84; -0.83] |
| P − prog (pp) | -0.46 [-0.83; -0.06] | -1.33 [-1.83; -0.81] |

*com corte*

5275 horas em 552 dias.

| método | NMAE % cap. | NRMSE % cap. |
|---|---|---|
| P | 15.92 [14.91; 17.06] | 20.98 [19.69; 22.33] |
| N | 15.92 [14.93; 17.07] | 20.98 [19.69; 22.33] |
| Np | 15.92 [14.91; 17.07] | 20.98 [19.70; 22.32] |
| prev | 19.46 [18.02; 21.13] | 26.50 [24.62; 28.53] |
| prog | 16.48 [15.18; 18.03] | 23.06 [21.46; 24.97] |
| N − P (pp) | +0.01 [-0.01; +0.03] | +0.00 [-0.02; +0.02] |
| N − prev (pp) | -3.53 [-4.51; -2.53] | -5.52 [-6.72; -4.27] |
| N − prog (pp) | -0.55 [-1.50; +0.30] | -2.08 [-3.25; -1.06] |
| P − prog (pp) | -0.56 [-1.53; +0.28] | -2.08 [-3.26; -1.07] |

*sem corte*

10115 horas em 641 dias.

| método | NMAE % cap. | NRMSE % cap. |
|---|---|---|
| P | 16.01 [15.54; 16.58] | 20.15 [19.56; 20.82] |
| N | 16.00 [15.53; 16.56] | 20.13 [19.55; 20.81] |
| Np | 16.03 [15.55; 16.59] | 20.16 [19.57; 20.83] |
| prev | 16.22 [15.65; 16.80] | 20.74 [20.07; 21.44] |
| prog | 16.41 [15.84; 17.02] | 21.06 [20.37; 21.77] |
| N − P (pp) | -0.02 [-0.04; -0.00] | -0.01 [-0.03; +0.00] |
| N − prev (pp) | -0.22 [-0.57; +0.15] | -0.61 [-1.08; -0.14] |
| N − prog (pp) | -0.42 [-0.77; -0.03] | -0.92 [-1.40; -0.44] |
| P − prog (pp) | -0.40 [-0.75; -0.01] | -0.91 [-1.39; -0.43] |

**Malhadinha** (saída entregue; CRPS completo e RMSE da mediana da grade em MW)

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|
| P | 2.663 | 4.858 | 0.534 | 0.807 | 11.6 | 0.0603 |
| N | 2.664 | 4.861 | 0.535 | 0.806 | 11.6 | 0.0597 |
| Np | 2.667 | 4.864 | 0.534 | 0.806 | 11.6 | 0.0600 |
| P_L | 2.744 | 5.014 | 0.522 | 0.804 | 11.9 | 0.0511 |
| N_L | 2.744 | 5.021 | 0.524 | 0.804 | 11.9 | 0.0514 |
| Np_L | 2.758 | 5.042 | 0.525 | 0.804 | 12.0 | 0.0528 |

| comparação | CRPS | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2026 |
|---|---|---|---|---|---|
| N vs P | -0.04 % [-0.11; +0.04] | -0.08 % [-0.18; +0.03] | +0.03 % [-0.09; +0.13] | -0.05 % [-0.12; +0.02] | -0.00 % [-0.10; +0.08] |
| N vs Np | +0.09 % [-0.00; +0.20] | +0.13 % [+0.00; +0.28] | +0.03 % [-0.08; +0.14] | +0.06 % [-0.03; +0.15] | +0.00 % [-0.09; +0.08] |
| Np vs P | -0.13 % [-0.22; -0.05] | -0.21 % [-0.36; -0.09] | -0.00 % [-0.06; +0.05] | -0.11 % [-0.21; -0.03] | -0.00 % [-0.07; +0.05] |
| N_L vs P_L | +0.02 % [-0.22; +0.33] | +0.02 % [-0.38; +0.50] | +0.03 % [-0.26; +0.30] | -0.13 % [-0.39; +0.14] | -0.02 % [-0.31; +0.22] |
| N_L vs Np_L | +0.50 % [+0.09; +1.00] | +0.68 % [+0.08; +1.43] | +0.23 % [-0.09; +0.49] | +0.43 % [+0.01; +0.91] | +0.18 % [-0.13; +0.43] |

Importância (ganho) no último ajuste de N (33 colunas): `ne_q10` 0.6 % (posição 25), `ne_q50` 0.7 % (posição 21), `ne_q90` 0.5 % (posição 27).

Métricas padrão, Malhadinha (q50 = mediana da grade entregue; capacidade 23.1 MW; IC de bloco de 7 dias):

*todas as horas*

15390 horas em 645 dias.

| método | NMAE % cap. | NRMSE % cap. |
|---|---|---|
| P | 16.35 [15.64; 17.23] | 21.02 [20.21; 22.03] |
| N | 16.35 [15.64; 17.23] | 21.03 [20.22; 22.04] |
| Np | 16.36 [15.66; 17.24] | 21.05 [20.23; 22.05] |
| prev | 19.47 [18.73; 20.47] | 24.98 [24.05; 26.19] |
| prog | 18.60 [17.84; 19.60] | 24.21 [23.27; 25.42] |
| N − P (pp) | +0.00 [-0.01; +0.01] | +0.01 [-0.00; +0.02] |
| N − prev (pp) | -3.12 [-3.81; -2.46] | -3.95 [-4.68; -3.26] |
| N − prog (pp) | -2.25 [-2.92; -1.60] | -3.17 [-3.92; -2.48] |
| P − prog (pp) | -2.25 [-2.92; -1.61] | -3.18 [-3.93; -2.50] |

*com corte*

4949 horas em 539 dias.

| método | NMAE % cap. | NRMSE % cap. |
|---|---|---|
| P | 15.57 [14.22; 17.05] | 20.86 [19.22; 22.61] |
| N | 15.59 [14.23; 17.07] | 20.89 [19.24; 22.65] |
| Np | 15.59 [14.24; 17.08] | 20.89 [19.24; 22.64] |
| prev | 18.22 [16.43; 20.45] | 24.71 [22.46; 27.26] |
| prog | 14.97 [13.30; 17.03] | 21.37 [19.06; 24.07] |
| N − P (pp) | +0.01 [-0.01; +0.04] | +0.03 [+0.00; +0.06] |
| N − prev (pp) | -2.63 [-3.95; -1.47] | -3.82 [-5.29; -2.34] |
| N − prog (pp) | +0.61 [-0.37; +1.57] | -0.48 [-1.84; +0.85] |
| P − prog (pp) | +0.60 [-0.38; +1.57] | -0.51 [-1.87; +0.84] |

*sem corte*

10441 horas em 641 dias.

| método | NMAE % cap. | NRMSE % cap. |
|---|---|---|
| P | 16.71 [15.97; 17.60] | 21.10 [20.23; 22.10] |
| N | 16.71 [15.97; 17.60] | 21.10 [20.23; 22.10] |
| Np | 16.72 [15.99; 17.62] | 21.12 [20.24; 22.13] |
| prev | 20.07 [19.23; 21.22] | 25.10 [24.06; 26.44] |
| prog | 20.31 [19.49; 21.47] | 25.44 [24.41; 26.74] |
| N − P (pp) | -0.00 [-0.02; +0.01] | +0.00 [-0.02; +0.02] |
| N − prev (pp) | -3.36 [-4.36; -2.50] | -4.01 [-5.08; -3.06] |
| N − prog (pp) | -3.60 [-4.61; -2.76] | -4.34 [-5.43; -3.36] |
| P − prog (pp) | -3.60 [-4.60; -2.76] | -4.34 [-5.43; -3.37] |

### Portão G114

| item | vale? |
|---|---|
| 1 CRPS de N contra P com IC > 0 (Cacimbas) | **não vale** |
| 2 N contra Np com IC > 0 | vale |
| 3 item 6: N contra P em 2026 ≥ 0 | **não vale** |
| 4 RMSE da mediana de N contra P ≥ 0 | vale |
| 5 cobertura de N 0,80 ± 0,03 | vale |
| 6 controle Malhadinha (N contra P: pontual ≥ 0 e limite inferior ≥ −0,5 %, CRPS e RMSE) | **não vale** |
| 7 igualdade e insumo (P = caches de produção, `target_time` do NE = da usina, NaN ≤ 3 %) | vale |

**Resultado de G114:** **não vale**: a variante fica **descritiva**, nada é emitido nem declarado.

<!-- G114 {"family": false, "holds": false, "items": {"1_crps": false, "2_placebo": true, "3_2026": false, "4_rmse": true, "5_cover": true, "6_control": false, "7_equality": true}} -->

### Família de Holm (relato)

Recorte 2026, Cacimbas, N contra P: CRPS -0.01 % [-0.12; +0.11], RMSE -0.03 % [-0.15; +0.08] → não entra na família.

### Leitura (escrita depois dos números, não decide nada)

- **O portão G114 não vale** (itens 1, 3 e 6). Na Cacimbas, N contra P fica em +0,03 % [−0,04; +0,11] no CRPS completo entregue, com −0,01 % em 2026 e +0,04 % no RMSE da mediana. O item 2 (N contra Np +0,10 % [+0,01; +0,19]) vale sobretudo porque o placebo piora a produção (Np contra P −0,07 % [−0,14; −0,00]), e não porque N ganhe.
- **O efeito no LightGBM é pequeno e não aparece em 2026.** No LightGBM sozinho, N_L contra P_L dá +0,19 % [−0,10; +0,50] (2025 +0,43 % [+0,07; +0,83]; 2026 −0,16 %). A saída entregue fica com ~0,15 desse efeito (+0,03 / +0,19), a diluição declarada no registro. Mesmo sem a diluição não haveria ganho com IC > 0. As 3 colunas somam 5,3 % do ganho do último ajuste da Cacimbas (posições 12, 13 e 16 de 33) e 1,8 % na Malhadinha.
- **Malhadinha (controle):** N contra P −0,04 % [−0,11; +0,04] no CRPS e −0,05 % no RMSE. O limite inferior respeita −0,5 %, mas a estimativa pontual é negativa, e por isso o item 6 falha.
- **Métricas padrão:** a mudança é invisível no NMAE (Cacimbas N − P −0,01 pp). A produção já vence o ONS `prog` na Cacimbas (P − prog −0,46 pp [−0,83; −0,06]), e N não muda isso.
- **Verificações:** P reproduz os caches de produção nas duas usinas (|Δ| = 0), e o CRPS e o RMSE de P da Cacimbas (9,693 e 17,603 MW) são os da H110, um estudo independente. A 2ª execução completa (2026-10-25, 11:04–11:24 BRT) deu este texto e o `gate.json` byte a byte iguais, salvo a linha do load ([[2.78, 3.03, 3.72], [28.03, 16.36, 10.54]]), e as walk-forwards salvas (`*_raws.pkl`) idênticas (`cmp`). NaN nas colunas do NE: 0,16 % das horas pontuadas (o dia de emissão 2026-10-12 fica fora do cache).
- **Destino:** descritiva. Nada é declarado nem emitido. A previsão do NE da mesma emissão não ajuda as usinas pelo LightGBM. Pô-la nos membros neurais, ou usar a previsão entregue do NE no lugar da crua, seria outro registro.
