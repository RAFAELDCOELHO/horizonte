# Eólicas das usinas: o regime do corte numa etapa de localização depois da mistura de produção (H110)

## Pré-registro

Escrito em 2026-10-24 **antes** de qualquer código de estudo e de qualquer número desta hipótese. Antes do congelamento só se fez leitura de código e de documentos: `docs/results/ne_points_cut.md` (H108, com o resultado), `docs/results/plants_points.md` (H106, com o resultado), `docs/results/curtailment_tournament.md` (com o resultado), as linhas H74, H86, H99 e H106 do ledger, `scripts/experiments/plants_points.py`, `plants_ens_mos.py` (`mix`, `deliver`, `score`), `ne_points_cut.py` (`donor_1`, `donor_3`), `ne_gefs_potential.py` (`cut_columns`, `load_cut`), `src/data/cut_features.py` (`load_cut_hourly`, `cut_state_features`), `scripts/plants_d1.py` (`recipe`, `apply_bias`, `mix_with_members`) e `src/models/d1.py` (`_PARAMS`, `WIND_PARAMS`, `WIND_BIAS`). Nenhum corte por usina foi lido, nenhum resíduo da mistura foi calculado, nenhum modelo foi ajustado e nenhum número de nenhum braço abaixo existe. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo, com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** com a linha do ledger (item 7), antes do código. Regra do sha256 do texto: da linha `## Pré-registro` até a linha anterior à primeira linha que começa por `## Resultado` ou por `## Desvio do pré-registro` (ou o fim do arquivo), sem as quebras de linha finais (`algo_gate.prereg_sha`).

O estudo tem uma só parte, **H110a**, retrospectiva e de desenvolvimento, que decide só se a variante vira **candidata a sombra** na Cacimbas. Este estudo não declara nada.

### Origem da hipótese, e o que ela já viu

- **H108** (`ne_points_cut.md`), eólica agregada do NE: as duas colunas do regime do corte realizado (`cut_frac_last` de D−1 e `cut_frac_30d` de D−30..D−1) sobre a receita da H50 deram +3,41 % de CRPS completo, e venceram os placebos estritamente passados (D − 1 mês: +2,13 %; D − 3 meses: +1,83 %).
- **Torneio do corte** (`curtailment_tournament.md`), nas mesmas usinas, com o LightGBM sozinho da produção de então: a variante D (13 colunas de estado do corte da **própria usina**, 7 dias no máximo, e calendário) ganhou +1,8 % de RMSE na Cacimbas e +1,7 % na Malhadinha e não foi promovida (Malhadinha 2026 −0,2 %). O viés da mediana de A era **+5,21 MW nas horas com corte e −2,99 MW nas sem corte** na Cacimbas: um viés condicional ao regime.
- **A produção das usinas não tem nenhuma coluna de corte** (`plants_d1.recipe` e `plant_frame`; `add_cut_features` não é chamado pela produção). A saída entregue é 0,2 × o LightGBM + 0,8 × a média dos membros (AnEn, N-HiTS, TFT), com o viés de 14 dias por hora (`WIND_BIAS`) antes da mistura e o calibrador `mondrian_median_aci` depois.
- **Diluição (H86, H99, H106):** colunas que entram só no LightGBM chegam a ~0,2 do efeito na saída entregue; escolher o peso da mistura com dados não resolveu (H99: janela fixa, w = 0,9; H106: mês a mês, o peso sozinho piorou, Pw contra P −0,09 %).
- **H74** (`plants_cutband`): o P(corte) da H18 agrupa o calibrador (faixa, não a mediana); não é a mesma coisa que este estudo e não é alterado por ele.

Consequência, declarada antes: o período foi usado por muitos estudos das usinas; o portão G110 é **necessário, nunca suficiente**.

### Como a diluição é tratada (decidido aqui, antes de qualquer número)

A informação do corte **não entra no LightGBM**: entra numa **etapa de localização depois da mistura de produção**, que age sobre a saída inteira, sem tocar o peso 0,8, os membros, o viés de 14 dias nem o calibrador. Nenhum parâmetro é escolhido com dados. As colunas no LightGBM com a mistura de produção (Q8) e o LightGBM sozinho (P_L, Q_L) são **descritivos**, para medir o teto e a diluição.

**A etapa** (por usina, por braço e por mês M da walk-forward):

- **Entrada:** `final` = a mistura de produção já com o viés de 14 dias (`plants_ens_mos.mix` com w = 0,8, a entrada do calibrador), com quantis q0.1, q0.5, q0.9; `m50` = o seu q0.5; C = `capacity_mw` da usina.
- **Alvo:** o resíduo normalizado `r = (y − m50) / C`.
- **Colunas:** `hour`, `m50_frac` = m50 / C e as colunas de corte do braço (abaixo).
- **Modelo:** `lightgbm.LGBMRegressor` com `objective = "quantile"`, `alpha = 0,5` (a mediana do resíduo), `n_estimators = 300`, os hiperparâmetros de `models.d1.WIND_PARAMS` (4 folhas, taxa 0,05, `min_child_samples` 150, `subsample` 0,7, `subsample_freq` 1, `reg_lambda` 0, `colsample_bytree` 1) e os fixos de `models.d1._PARAMS` (`random_state` 0, `n_jobs` 1, `deterministic`, `force_row_wise`, `verbose` −1); sem parada antecipada.
- **Linhas de treino do mês M:** dia de emissão ≥ 2024-10-01 (`WARMUP_START`, as primeiras previsões fora da amostra) e alvo ≤ `obs_cutoff(M)` (D−1 23:00 do primeiro dia de M, o corte do refit mensal), com `r` e `m50` finitos. Com menos de **60** dias de emissão nessa janela, a etapa não age no mês (deslocamento 0).
- **Aplicação:** nas linhas de emissão do mês M, `q_τ ← q_τ + C · r̂` para τ ∈ {0,1; 0,5; 0,9} (o mesmo deslocamento nos três quantis), e depois o calibrador de produção (`dense_walk_forward` com `make_calibrator(CALIBRATOR["eol"])`) e o recorte em [0, C], como em `plants_ens_mos.deliver`.

### Hipótese

Na Cacimbas, uma etapa de localização depois da mistura de produção que conhece o regime do corte da usina e do NE em D−1 e nos 30 dias até D−1 reduz o CRPS completo da previsão entregue da D+1 contra a produção; o ganho vem do corte recente (placebos estritamente passados) e a Malhadinha não piora.

### Séries

`cacimbas` (usina prioritária; **única célula decisiva**, m = 1, IC de 95 %, os três ICs do portão ao mesmo tempo, interseção-união) e `malhadinha` (**controle**: nunca pode piorar). Emissão em D 13:00 BRT, alvo D+1 00 a 23 h, tudo em UTC−3.

### Dados e colunas

- **Corte da usina:** `data.cut_features.load_cut_hourly(plant)` (média horária do corte em MW, todas as razões do ONS, dos arquivos `RESTRICAO_COFF_EOLICA` de `data/raw/ons_curtailment/` desde 2024-02, por `ons_curtailment.load_plant_halfhourly`). `s(t)` = corte / C na grade horária. Para o dia de emissão D, com `t₀ = obs_cutoff(D)` (D−1 23:00):
  - `pcut_d1` = média de `s` nas 24 horas que terminam em `t₀` (NaN se faltar alguma);
  - `pcut_30d` = média de `s` nas 720 horas que terminam em `t₀` (NaN se faltar alguma).
- **Corte do NE:** `cut_frac_last` e `cut_frac_30d` da H108 (`ne_gefs_potential.cut_columns` sobre `ne_gefs_potential.load_cut`, defasagem 1), as mesmas em todas as usinas.
- **Ponto no tempo:** nenhuma das 4 colunas de D lê hora posterior a D−1 23:00 (`ons_curtailment.assert_curtailment_point_in_time` com defasagem 1; a hora de publicação do arquivo mensal está sendo medida desde 2026-10-25, `data/ons_detail/punctuality/`).
- **Doadores dos placebos:** `ne_points_cut.donor_1` (D − 1 mês, ou D − 2 meses se a distância for < 30 dias) e `ne_points_cut.donor_3` (D − 3 meses); o placebo de D recebe as **4** colunas calculadas para o dia de emissão do doador D' (a usina e o NE juntos). O dado mais novo lido é D' − 1 ≤ D − 31 dias, conferido pela guarda.
- **Quadro, membros, receita e calibrador:** os de produção das usinas (`plants_obs_wind.production_frame`, `cached_members`, que recusa treinar; `plants_d1.recipe`; `plants_ens_mos.deliver`), como na H106. Nada é baixado; a rede é recusada (`plants_ifs_ens.offline`, `NEML_NWP_OFFLINE=1`).

### Braços (por usina)

- **P** = produção exata (w = 0,8, sem etapa). Tem de reproduzir os caches de produção (`plants_obs_wind.reproduces_caches`), senão o estudo para.
- **R** (primário) = P + a etapa com `hour`, `m50_frac` e as 4 colunas de corte (`pcut_d1`, `pcut_30d`, `cut_frac_last`, `cut_frac_30d`).
- **R1** (placebo 1) = R com as 4 colunas do doador `donor_1`.
- **R3** (placebo 2) = R com as 4 colunas do doador `donor_3`.
- **Descritivos:** R0 (a etapa só com `hour` e `m50_frac`: o efeito da etapa sem o corte), Rpl (só as 2 da usina), Rne (só as 2 do NE), Q8 (as 4 colunas de corte no LightGBM, a mistura de produção, sem etapa), P_L e Q_L (o LightGBM sozinho, sem as e com as 4 colunas, com viés e calibrador, sem a mistura).

### H110a: retrospectiva (desenvolvimento, sem veredito)

#### Janela, linhas e métricas

Dias de emissão **2025-01-01..2026-10-12**; linhas pontuadas: `pit_recal.scored_rows` sobre todos os braços entregues (realizado, grade densa de 99 níveis e intervalo entregue finitos em todos), como na H106.

- **Primária:** ganho relativo do **CRPS completo** da saída entregue de R contra P na Cacimbas, IC 95 % de bloco móvel de 7 dias (`algo_gate.block_skill_ci`, 1000 sorteios, semente 0).
- **Secundárias:** R contra R1 e contra R3; o RMSE da mediana da grade densa (`models.d1.block_bootstrap_skill`); por ano; cobertura do intervalo entregue de 80 %; P(y ≤ q50); desvio máximo do PIT de 10 classes.
- **Descritivas (não decidem):** R0, Rpl, Rne, Q8, R1 e R3 contra P; R contra R0; Q_L contra P_L; a importância das colunas no último ajuste da etapa de R; o deslocamento médio |C · r̂| em MW nas horas com e sem corte; NMAE e NRMSE em % da capacidade de P, R, Q8 e do ONS `prev`/`prog` (`standard_metrics.plant_ons`, `score`), em todas as horas, com corte e sem corte (corte do ONS > 1 % da capacidade, estratificação depois do fato), com as diferenças R − P, R − prev e R − prog.

#### Portão G110 (vira candidata a sombra?)

Calculado por `scripts/experiments/plants_cut.py --stage describe`, a criar depois do commit deste registro. Vale se, ao mesmo tempo:

1. **CRPS completo (Cacimbas):** ganho de R contra P com limite inferior do IC 95 % > 0;
2. **Placebo do mês anterior (Cacimbas):** ganho de CRPS completo de R contra R1 com limite inferior do IC 95 % > 0;
3. **Placebo do trimestre anterior (Cacimbas):** ganho de CRPS completo de R contra R3 com limite inferior do IC 95 % > 0;
4. **2026 (Cacimbas):** estimativa pontual do ganho de CRPS completo de R contra P em 2026-01-01..2026-10-12 ≥ 0;
5. **RMSE (Cacimbas):** ganho pontual do RMSE da mediana de R contra P ≥ 0;
6. **Calibração (Cacimbas):** cobertura do intervalo entregue de 80 % de R em **0,80 ± 0,03** e desvio máximo do PIT de R ≤ o de P + 0,01;
7. **Controle (Malhadinha), nunca piorar:** R da Malhadinha contra a P da Malhadinha, em CRPS completo **e** em RMSE da mediana: estimativa pontual ≥ 0 **e** limite inferior do IC 95 % ≥ −0,5 %;
8. **Igualdade:** P reproduz os caches de produção nas duas usinas, e a entrega com deslocamento zero em todos os meses é `plants_ens_mos.deliver` com w = 0,8 bit a bit.

Se G110 vale, a variante R é **candidata a sombra** `plants_cut` na Cacimbas (rótulo máximo; nada é declarado por este estudo; declarar depende da medida de pontualidade do arquivo mensal do corte, como na H108). Se não vale, fica **descritiva**.

#### Ressalvas declaradas antes

- **Safra do corte:** o ONS reprocessa o conjunto de restrição (todo 2024-04..2026-05 em 2026-10-05); o estudo vê a versão consolidada.
- **Defasagem de publicação** medida num dia só no NE (e em quatro dias no arquivo de detalhe); sem braço de defasagem 2 aqui (a H108 o descreveu no NE).
- **A etapa e o viés de 14 dias** corrigem o mesmo tipo de erro (viés recente por hora); R0 mede o que a etapa faz sem o corte.

### Vazamento: testes exigidos antes de qualquer número

Todos vistos primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_plants_cut.py`, em mundos sintéticos:

1. **As colunas da usina são de ponto no tempo e à mão.** `pcut_d1` e `pcut_30d` de D batem com as médias à mão das 24 e das 720 horas até D−1 23:00; corromper o corte a partir de D 00:00 não as muda; uma versão que lê até D 23:00 é apanhada pela guarda.
2. **Os placebos são do passado.** As 4 colunas de R1 e R3 em D são as de R no dia doador; corromper o corte da usina e do NE a partir de D − 30 dias não as muda; um doador a menos de 30 dias de D é apanhado pela guarda.
3. **A etapa só lê a sua janela.** Corromper o realizado e a mistura nas linhas com alvo > `obs_cutoff(M)` não muda o modelo nem o deslocamento do mês M; corromper dentro da janela os muda; com menos de 60 dias na janela, o deslocamento é 0.
4. **Envenenamento do futuro, tolerância zero.** Corromper o realizado posterior ao corte do mês, o NWP e o corte posteriores deixa os quantis entregues de R (intervalo e grade densa) de todos os dias de emissão até D idênticos; corromper a partir de D−2 os muda.
5. **A produção fica intacta:** P é `plants_ens_mos.deliver` com w = 0,8 bit a bit, a entrega com deslocamento zero é P bit a bit, e o deslocamento é o mesmo nos três quantis.

### Família de Holm (política do ledger, item 6)

A incumbente equivalente é a **produção** das usinas. R só entraria na família de promoção se G110 valesse **e** vencesse P no recorte 2026-01-01..2026-10-12, na Cacimbas, com IC 95 % > 0 em CRPS completo **e** em RMSE da mediana. Relatado, não declarado.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12, inclusive o G110; os descritivos; qualquer variante derivada depois de ver o resultado (outras colunas, outra janela, outro modelo da etapa, outros hiperparâmetros, um deslocamento por quantil, a etapa sem o calibrador, a solar, o NE agregado): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda `src/`, `scripts/plants_d1.py`, a emissão, a receita, a mistura, o calibrador nem a faixa servida das usinas, nem `config/`. Não declara sombra. Não baixa dado nem acessa a rede. Não reajusta nada depois de ver resultado.

### Como rodar (a criar depois do commit deste registro)

```
NEML_NWP_OFFLINE=1 OMP_NUM_THREADS=3 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 python scripts/experiments/plants_cut.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/plants_cut.py --stage describe` em 2026-10-25. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a variante vira candidata a sombra (portão G110), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do pré-registro (`tests/experiments/test_plants_cut.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número.

Insumos: o quadro de produção das usinas (`plants_obs_wind.production_frame`), os membros do cache de produção (`plants_obs_wind.cached_members`), o corte por usina e o do NE dos arquivos mensais do ONS em `data/raw/ons_curtailment/`, o calibrador `mondrian_median_aci` e o cache do ONS de `ons_compare` (métricas padrão). Versões: pandas 3.0.6, numpy 2.5.4, lightgbm 4.7.0. Load médio no início e no fim: [3.27, 3.2, 3.65].

### Verificações

- Cacimbas: 15438 horas pontuadas em 647 dias, as mesmas em todos os braços; P contra os caches de produção → reproduz ({"lgbm": {"rows": 17646, "missing": 0, "max_abs": 0.0}, "seed": {"rows": 17646, "missing": 0, "max_abs": 0.0}}); entrega com deslocamento zero → P bit a bit; meses com a etapa ativa em R: 23; NaN nas 4 colunas de corte das linhas pontuadas: {"pcut_d1": 0.0, "pcut_30d": 0.0, "cut_frac_last": 0.0, "cut_frac_30d": 0.0}.
- Malhadinha: 15438 horas pontuadas em 647 dias, as mesmas em todos os braços; P contra os caches de produção → reproduz ({"lgbm": {"rows": 17646, "missing": 0, "max_abs": 0.0}, "seed": {"rows": 17646, "missing": 0, "max_abs": 0.0}}); entrega com deslocamento zero → P bit a bit; meses com a etapa ativa em R: 23; NaN nas 4 colunas de corte das linhas pontuadas: {"pcut_d1": 0.0, "pcut_30d": 0.0, "cut_frac_last": 0.0, "cut_frac_30d": 0.0}.

**Cacimbas** (saída entregue; CRPS completo e RMSE da mediana da grade em MW)

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|
| P | 9.693 | 17.603 | 0.523 | 0.799 | 43.3 | 0.0292 |
| R | 9.944 | 18.223 | 0.511 | 0.801 | 43.5 | 0.0314 |
| R1 | 9.971 | 18.277 | 0.507 | 0.801 | 43.8 | 0.0280 |
| R3 | 9.913 | 18.243 | 0.526 | 0.799 | 43.3 | 0.0315 |
| R0 | 9.773 | 18.026 | 0.511 | 0.800 | 42.8 | 0.0275 |
| Rpl | 9.871 | 18.137 | 0.506 | 0.801 | 43.0 | 0.0309 |
| Rne | 9.978 | 18.234 | 0.517 | 0.800 | 43.5 | 0.0342 |
| Q8 | 9.688 | 17.597 | 0.520 | 0.800 | 43.2 | 0.0294 |
| P_L | 9.928 | 18.007 | 0.512 | 0.800 | 43.8 | 0.0253 |
| Q_L | 9.933 | 18.049 | 0.507 | 0.800 | 44.1 | 0.0247 |

| comparação | CRPS | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2026 |
|---|---|---|---|---|---|
| R vs P | -2.59 % [-3.67; -1.44] | -2.92 % [-4.63; -1.40] | -2.10 % [-3.70; -0.42] | -3.52 % [-4.71; -2.31] | -3.07 % [-4.56; -1.40] |
| R vs R1 | +0.27 % [-1.17; +1.85] | +0.78 % [-1.46; +3.04] | -0.50 % [-2.55; +1.60] | +0.29 % [-1.28; +2.23] | -1.04 % [-3.04; +0.95] |
| R vs R3 | -0.31 % [-1.62; +1.21] | -0.06 % [-2.08; +2.13] | -0.69 % [-2.50; +1.40] | +0.11 % [-1.30; +1.66] | -0.84 % [-2.56; +1.11] |
| R0 vs P | -0.82 % [-1.45; -0.22] | -1.12 % [-1.96; -0.24] | -0.38 % [-1.00; +0.34] | -2.41 % [-3.20; -1.58] | -1.55 % [-2.20; -0.71] |
| R vs R0 | -1.75 % [-2.85; -0.70] | -1.77 % [-3.47; -0.24] | -1.71 % [-3.31; -0.16] | -1.09 % [-2.27; +0.13] | -1.49 % [-3.08; -0.01] |
| Rpl vs P | -1.84 % [-3.10; -0.72] | -2.44 % [-4.23; -0.97] | -0.94 % [-2.13; +0.57] | -3.04 % [-4.19; -1.85] | -2.24 % [-3.25; -0.94] |
| Rne vs P | -2.94 % [-4.10; -1.81] | -3.32 % [-5.06; -1.65] | -2.37 % [-3.59; -1.10] | -3.58 % [-4.78; -2.38] | -2.97 % [-4.30; -1.64] |
| R1 vs P | -2.87 % [-4.05; -1.87] | -3.73 % [-5.60; -2.17] | -1.59 % [-2.63; -0.54] | -3.83 % [-5.45; -2.46] | -2.00 % [-3.00; -0.93] |
| R3 vs P | -2.27 % [-3.32; -1.34] | -2.85 % [-4.37; -1.60] | -1.40 % [-2.77; -0.19] | -3.63 % [-4.78; -2.57] | -2.21 % [-3.43; -1.05] |
| Q8 vs P | +0.05 % [-0.08; +0.19] | +0.15 % [-0.05; +0.37] | -0.09 % [-0.24; +0.03] | +0.03 % [-0.11; +0.20] | -0.14 % [-0.27; -0.03] |
| Q_L vs P_L | -0.05 % [-0.65; +0.55] | +0.09 % [-0.87; +1.08] | -0.27 % [-0.96; +0.19] | -0.24 % [-0.85; +0.44] | -0.51 % [-1.12; -0.05] |

Importância (ganho) no último ajuste da etapa de R: `pcut_30d` 24.8 %, `cut_frac_last` 23.5 %, `cut_frac_30d` 19.9 %, `m50_frac` 16.4 %, `pcut_d1` 12.5 %, `hour` 2.9 %. Deslocamento médio |C · r̂| de R nas linhas pontuadas: 3.24 MW (com corte 3.20, sem corte 3.26).

Métricas padrão, Cacimbas (q50 = mediana da grade entregue; capacidade 86.1 MW; IC de bloco de 7 dias):

*todas as horas*

15390 horas em 645 dias.

| método | NMAE % cap. | NRMSE % cap. |
|---|---|---|
| P | 15.98 [15.45; 16.56] | 20.44 [19.82; 21.16] |
| R | 16.42 [15.86; 17.05] | 21.16 [20.46; 21.94] |
| Q8 | 15.98 [15.46; 16.56] | 20.43 [19.83; 21.15] |
| prev | 17.33 [16.62; 18.15] | 22.88 [21.90; 23.94] |
| prog | 16.44 [15.81; 17.16] | 21.76 [20.98; 22.66] |
| R − P (pp) | +0.44 [+0.21; +0.66] | +0.72 [+0.48; +0.96] |
| R − prev (pp) | -0.91 [-1.46; -0.39] | -1.72 [-2.41; -1.08] |
| R − prog (pp) | -0.02 [-0.50; +0.46] | -0.60 [-1.18; -0.00] |
| P − prog (pp) | -0.46 [-0.83; -0.06] | -1.33 [-1.83; -0.81] |

*com corte*

5275 horas em 552 dias.

| método | NMAE % cap. | NRMSE % cap. |
|---|---|---|
| P | 15.92 [14.91; 17.06] | 20.98 [19.69; 22.33] |
| R | 16.37 [15.22; 17.56] | 21.65 [20.21; 23.08] |
| Q8 | 15.86 [14.85; 16.97] | 20.90 [19.65; 22.19] |
| prev | 19.46 [18.02; 21.13] | 26.50 [24.62; 28.53] |
| prog | 16.48 [15.18; 18.03] | 23.06 [21.46; 24.97] |
| R − P (pp) | +0.46 [+0.11; +0.79] | +0.67 [+0.24; +1.07] |
| R − prev (pp) | -3.08 [-4.18; -1.98] | -4.86 [-6.17; -3.55] |
| R − prog (pp) | -0.10 [-1.17; +0.80] | -1.41 [-2.70; -0.31] |
| P − prog (pp) | -0.56 [-1.53; +0.28] | -2.08 [-3.26; -1.07] |

*sem corte*

10115 horas em 641 dias.

| método | NMAE % cap. | NRMSE % cap. |
|---|---|---|
| P | 16.01 [15.54; 16.58] | 20.15 [19.56; 20.82] |
| R | 16.44 [15.94; 17.02] | 20.90 [20.28; 21.65] |
| Q8 | 16.04 [15.57; 16.61] | 20.18 [19.59; 20.86] |
| prev | 16.22 [15.65; 16.80] | 20.74 [20.07; 21.44] |
| prog | 16.41 [15.84; 17.02] | 21.06 [20.37; 21.77] |
| R − P (pp) | +0.43 [+0.19; +0.70] | +0.75 [+0.49; +1.05] |
| R − prev (pp) | +0.22 [-0.23; +0.74] | +0.16 [-0.38; +0.72] |
| R − prog (pp) | +0.03 [-0.44; +0.56] | -0.16 [-0.78; +0.46] |
| P − prog (pp) | -0.40 [-0.75; -0.01] | -0.91 [-1.39; -0.43] |

**Malhadinha** (saída entregue; CRPS completo e RMSE da mediana da grade em MW)

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|
| P | 2.663 | 4.858 | 0.534 | 0.807 | 11.6 | 0.0603 |
| R | 2.763 | 5.149 | 0.504 | 0.804 | 11.7 | 0.0478 |
| R1 | 2.726 | 5.102 | 0.510 | 0.805 | 11.7 | 0.0476 |
| R3 | 2.726 | 5.110 | 0.519 | 0.806 | 11.7 | 0.0505 |
| R0 | 2.685 | 5.071 | 0.524 | 0.806 | 11.4 | 0.0513 |
| Rpl | 2.766 | 5.184 | 0.516 | 0.805 | 11.8 | 0.0507 |
| Rne | 2.759 | 5.166 | 0.520 | 0.806 | 11.6 | 0.0497 |
| Q8 | 2.660 | 4.847 | 0.533 | 0.806 | 11.6 | 0.0593 |
| P_L | 2.744 | 5.014 | 0.522 | 0.804 | 11.9 | 0.0511 |
| Q_L | 2.730 | 4.974 | 0.506 | 0.804 | 11.8 | 0.0465 |

| comparação | CRPS | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2026 |
|---|---|---|---|---|---|
| R vs P | -3.75 % [-5.41; -2.29] | -3.87 % [-5.94; -1.91] | -3.59 % [-5.57; -0.98] | -5.97 % [-7.73; -4.34] | -5.87 % [-8.09; -3.45] |
| R vs R1 | -1.36 % [-3.19; +0.54] | -1.06 % [-3.51; +1.35] | -1.81 % [-3.98; +0.92] | -0.91 % [-3.04; +1.30] | -1.98 % [-4.24; +0.44] |
| R vs R3 | -1.38 % [-3.19; +0.30] | -0.58 % [-2.90; +1.60] | -2.64 % [-4.85; +0.10] | -0.76 % [-2.39; +0.87] | -2.64 % [-4.74; -0.19] |
| R0 vs P | -0.81 % [-1.90; +0.26] | -0.95 % [-2.50; +0.56] | -0.61 % [-1.79; +0.67] | -4.37 % [-5.60; -3.21] | -3.70 % [-5.20; -2.12] |
| R vs R0 | -2.92 % [-4.36; -1.60] | -2.89 % [-4.80; -1.17] | -2.96 % [-5.05; -0.67] | -1.53 % [-2.91; -0.24] | -2.09 % [-4.06; +0.02] |
| Rpl vs P | -3.88 % [-5.80; -2.14] | -5.36 % [-8.26; -2.88] | -1.61 % [-3.46; +0.55] | -6.70 % [-9.25; -4.70] | -4.00 % [-5.99; -1.98] |
| Rne vs P | -3.60 % [-5.25; -2.03] | -4.02 % [-6.51; -1.46] | -2.96 % [-4.20; -1.23] | -6.33 % [-8.40; -4.42] | -5.04 % [-6.56; -3.03] |
| R1 vs P | -2.37 % [-3.65; -1.13] | -2.78 % [-4.86; -0.91] | -1.74 % [-2.95; -0.61] | -5.02 % [-7.03; -3.28] | -3.81 % [-5.28; -2.33] |
| R3 vs P | -2.34 % [-3.70; -0.89] | -3.27 % [-5.47; -1.37] | -0.92 % [-2.39; +0.49] | -5.17 % [-7.13; -3.30] | -3.15 % [-4.79; -1.49] |
| Q8 vs P | +0.12 % [-0.07; +0.33] | +0.30 % [+0.02; +0.58] | -0.14 % [-0.31; -0.02] | +0.23 % [+0.02; +0.48] | -0.14 % [-0.30; -0.01] |
| Q_L vs P_L | +0.52 % [-0.39; +1.53] | +1.22 % [-0.19; +2.65] | -0.50 % [-1.29; +0.19] | +0.79 % [-0.15; +1.88] | -0.61 % [-1.47; +0.12] |

Importância (ganho) no último ajuste da etapa de R: `m50_frac` 38.9 %, `cut_frac_last` 17.8 %, `pcut_30d` 17.5 %, `cut_frac_30d` 9.3 %, `pcut_d1` 8.6 %, `hour` 8.0 %. Deslocamento médio |C · r̂| de R nas linhas pontuadas: 1.20 MW (com corte 1.27, sem corte 1.17).

Métricas padrão, Malhadinha (q50 = mediana da grade entregue; capacidade 23.1 MW; IC de bloco de 7 dias):

*todas as horas*

15390 horas em 645 dias.

| método | NMAE % cap. | NRMSE % cap. |
|---|---|---|
| P | 16.35 [15.64; 17.23] | 21.02 [20.21; 22.03] |
| R | 16.89 [16.10; 17.85] | 22.26 [21.28; 23.41] |
| Q8 | 16.30 [15.62; 17.15] | 20.97 [20.16; 21.96] |
| prev | 19.47 [18.73; 20.47] | 24.98 [24.05; 26.19] |
| prog | 18.60 [17.84; 19.60] | 24.21 [23.27; 25.42] |
| R − P (pp) | +0.55 [+0.25; +0.88] | +1.24 [+0.90; +1.62] |
| R − prev (pp) | -2.58 [-3.37; -1.79] | -2.72 [-3.58; -1.91] |
| R − prog (pp) | -1.70 [-2.49; -0.93] | -1.95 [-2.77; -1.11] |
| P − prog (pp) | -2.25 [-2.92; -1.61] | -3.18 [-3.93; -2.50] |

*com corte*

4949 horas em 539 dias.

| método | NMAE % cap. | NRMSE % cap. |
|---|---|---|
| P | 15.57 [14.22; 17.05] | 20.86 [19.22; 22.61] |
| R | 15.19 [13.53; 17.00] | 21.39 [19.28; 23.64] |
| Q8 | 15.38 [14.07; 16.82] | 20.64 [19.04; 22.37] |
| prev | 18.22 [16.43; 20.45] | 24.71 [22.46; 27.26] |
| prog | 14.97 [13.30; 17.03] | 21.37 [19.06; 24.07] |
| R − P (pp) | -0.38 [-0.99; +0.20] | +0.53 [-0.28; +1.29] |
| R − prev (pp) | -3.03 [-4.47; -1.80] | -3.32 [-4.92; -1.88] |
| R − prog (pp) | +0.22 [-0.90; +1.21] | +0.02 [-1.20; +1.22] |
| P − prog (pp) | +0.60 [-0.38; +1.57] | -0.51 [-1.87; +0.84] |

*sem corte*

10441 horas em 641 dias.

| método | NMAE % cap. | NRMSE % cap. |
|---|---|---|
| P | 16.71 [15.97; 17.60] | 21.10 [20.23; 22.10] |
| R | 17.70 [16.89; 18.66] | 22.66 [21.74; 23.75] |
| Q8 | 16.74 [15.99; 17.63] | 21.13 [20.24; 22.14] |
| prev | 20.07 [19.23; 21.22] | 25.10 [24.06; 26.44] |
| prog | 20.31 [19.49; 21.47] | 25.44 [24.41; 26.74] |
| R − P (pp) | +0.99 [+0.62; +1.38] | +1.56 [+1.14; +1.99] |
| R − prev (pp) | -2.37 [-3.41; -1.42] | -2.44 [-3.59; -1.42] |
| R − prog (pp) | -2.61 [-3.68; -1.65] | -2.78 [-3.92; -1.75] |
| P − prog (pp) | -3.60 [-4.60; -2.76] | -4.34 [-5.43; -3.37] |

### Portão G110

| item | vale? |
|---|---|
| 1 CRPS de R contra P com IC > 0 (Cacimbas) | **não vale** |
| 2 R contra R1 (doador do mês anterior) com IC > 0 | **não vale** |
| 3 R contra R3 (doador de 3 meses antes) com IC > 0 | **não vale** |
| 4 R contra P em 2026 ≥ 0 | **não vale** |
| 5 RMSE da mediana de R contra P ≥ 0 | **não vale** |
| 6 cobertura de R 0,80 ± 0,03 e PIT ≤ P + 0,01 | vale |
| 7 controle Malhadinha (R contra P: pontual ≥ 0 e limite inferior ≥ −0,5 %, CRPS e RMSE) | **não vale** |
| 8 igualdade (P = caches de produção; deslocamento zero = P bit a bit) | vale |

**Resultado de G110:** **não vale**: a variante fica **descritiva**, nada é emitido nem declarado.

<!-- G110 {"family": false, "holds": false, "items": {"1_crps": false, "2_month": false, "3_quarter": false, "4_2026": false, "5_rmse": false, "6_calib": true, "7_control": false, "8_equality": true}} -->

### Família de Holm (relato)

Recorte 2026, Cacimbas, R contra P: CRPS -2.10 % [-3.70; -0.42], RMSE -3.07 % [-4.56; -1.40] → não entra na família.

### Leitura (escrita depois dos números; não decide)

- **2ª execução** byte a byte igual (o documento, salvo a linha do load, e `gate.json`).
- **A etapa piora as duas usinas, com e sem o corte.** R contra P −2,59 % [−3,67; −1,44] na Cacimbas e −3,75 % [−5,41; −2,29] na Malhadinha; a etapa sem o corte (R0) já perde −0,82 % [−1,45; −0,22], e as colunas de corte a pioram mais (R contra R0 −1,75 %). Fora da amostra o deslocamento não tem relação com o resíduo da mistura (correlação −0,03 na Cacimbas e −0,05 na Malhadinha nas linhas de 2025-01-01 em diante, dos `*_arm_*.parquet` gravados): a cadeia de produção (viés de 14 dias por hora antes da mistura e o calibrador depois) já tira o que é previsível do resíduo, e a etapa só soma ruído (|deslocamento| médio 3,2 MW na Cacimbas).
- **Não é erro de sinal.** Teste acrescentado depois dos números (`test_the_shift_has_the_sign_and_size_of_a_known_residual`): com y = q0.5 + 5 MW em todas as linhas, a etapa de dezembro desloca cada linha em +5 MW; o mutante com o sinal trocado é apanhado.
- **O corte não informa o LightGBM atual das usinas.** Q8 (as 4 colunas no LightGBM, a mistura de produção) +0,05 % [−0,08; +0,19] na Cacimbas, e o LightGBM sozinho Q_L contra P_L −0,05 % [−0,65; +0,55]: diferente da variante D do torneio (+1,8 % de RMSE no LightGBM de produção de então, com 13 colunas por hora da própria usina). O ganho da H108 no NE agregado não se transfere para as usinas por estas colunas.
- **Placebos ≈ R** (R contra R1 +0,27 %, contra R3 −0,31 %): as colunas não carregam sinal na etapa.
- **Métricas padrão:** a produção já erra menos que o ONS `prog` na Cacimbas (NMAE −0,46 pp [−0,83; −0,06]); R perde essa vantagem (−0,02 pp).

## Desvio do pré-registro

Escrito em 2026-10-24, **antes** de qualquer número desta hipótese (nenhum corte por usina foi lido do disco, nenhum braço rodou com dado real). A seção "## Pré-registro" não muda (sha256 `b42b250b1135…09945c`). São leituras que o texto deixou ao código; nenhuma muda o método, os braços, as métricas ou o portão.

1. **Teste 1, "uma versão que lê até D 23:00".** O controle vermelho chama `plant_cut_columns` com defasagem 0 (a hora mais nova lida passa a ser D 23:00) e exige `LeakageError`; a guarda tem o piso na defasagem de produção (`PUBLICATION_LAG_DAYS` = 1), como na H107.
2. **Janela da etapa, contada à mão.** Com a D+1, um alvo ≤ `obs_cutoff(M)` vem de um dia de emissão ≤ o primeiro dia de M − 2: no mundo sintético a janela de novembro de 2024 tem 30 dias (sem deslocamento) e a de dezembro 60 (a etapa age). O teste confere esses números à mão.
3. **Q8 e Q_L.** O LightGBM com as 4 colunas é o walk-forward de produção das usinas (`plants_obs_wind.walk_forward`) sobre o quadro com as colunas juntadas por dia de emissão; as colunas de corte não têm o prefixo de NWP, então a checagem de lacunas de NWP não as olha (NaN fica NaN).
4. **Mutantes** (cada um deixa `tests/experiments/test_plants_cut.py` vermelho; o código foi restaurado depois, 13 testes verdes): M1 a guarda da usina sem o piso da defasagem (1 falha); M2 as colunas da usina lendo o dia D (8); M3 `pcut_d1` em 48 h (1); M5 a etapa lendo os alvos do próprio mês (2); M6 sem a regra dos 60 dias (1); M7 o deslocamento só no q0.5 (1); M8 R1 com as colunas reais (1); M9 o placebo com as colunas da usina do próprio D (2). M4 (a guarda do doador na parte da usina inerte) **não** é apanhado: a guarda das colunas do NE (`ne_points_cut.past_columns`), com o mesmo doador, recusa antes; as duas ficam como travas redundantes.
