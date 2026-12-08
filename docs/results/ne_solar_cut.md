# Solar do NE: o regime do corte fotovoltaico realizado conhecido às 13:00 de D, com placebos estritamente passados (H109)

## Pré-registro

Escrito em 2026-10-24 (BRT; 2026-10-25 02:19 UTC) **antes** de qualquer código de estudo e de qualquer número desta hipótese. Antes do congelamento só se fez leitura de código e de documentos (`scripts/experiments/ne_points_cut.py` e `docs/results/ne_points_cut.md`, H108, com o resultado; `ne_gefs_potential.py`, H107; `ne_solar_obs.py` e `ne_solar_obs.md`, H104, com o resultado; `ne_solar_kt.py`, `recency_weights.py`, `pit_recal.py`, `plan_cut_state.py` e `plan_cut_state.md`, H81; `scripts/operational_d1.py`; `src/data/sources/ons_curtailment.py`; `src/data/cut_features.py`; `data/processed/curtailment_d1_report.md`) e uma checagem de **cobertura** do arquivo fotovoltaico (quantos dias têm as 24 horas; nenhum valor de corte, nenhuma fração, nenhuma acurácia). Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo, com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** com a linha do ledger (item 7), antes do código. Regra do sha256 do texto: da linha `## Pré-registro` até a linha anterior à primeira linha que começa por `## Resultado` ou por `## Desvio do pré-registro` (ou o fim do arquivo), sem as quebras de linha finais (`algo_gate.prereg_sha`).

O estudo tem uma só parte, **H109a**, retrospectiva e de desenvolvimento, que decide só se a variante vira **candidata a sombra**. Este estudo não declara nada.

### Origem da hipótese, e o que já se sabe (declarado: há evidência anterior contra)

- **H108** (`ne_points_cut.md`): na eólica do NE, AC (= A + `cut_frac_last` + `cut_frac_30d`, defasagem 1) contra A deu CRPS completo +3,41 % [+2,16; +4,74]; contra os placebos estritamente passados AC1 +2,13 % [+0,84; +3,38] e AC3 +1,83 % [+0,58; +2,91]; 2026 +5,03 %. Cerca de 40 % do ganho foi o nível do regime (AC1 e AC3 também venceram A), e em 2025 os ICs contra os placebos incluíram 0. Esta hipótese é a mesma família de colunas no **arquivo fotovoltaico** (`RESTRICAO_COFF_FOTOVOLTAICA`) e na base de **produção** da solar (não há receita de pontos na solar equivalente à A da eólica).
- **A distância externa** (`standard_metrics.md`, H89; `ne_solar_obs.md`, H104, mesma base P): nas horas de sol, NMAE da solar do NE com corte 7,62 % contra 6,73 % do ONS `prog`; sem corte 4,45 % contra 3,95 % (`prev`) / 4,02 % (`prog`). A maior parte das horas de sol do período tem corte (5 518 de 7 738 na H104).
- **H78** (`sol_twostage.md`): potencial × retenção falhou porque prever a retenção é o gargalo (−2,78 % [−5,18; −0,39]). Aqui não se prevê a retenção: o regime recente entra como duas colunas do modelo de produção.
- **Evidência anterior contra, do mesmo arquivo** (`scripts/experiments/curtailment_d1.py`, relatório `data/processed/curtailment_d1_report.md`, sem doc em `docs/results`, citado no ledger): quatro colunas de estado do corte realizado (a fração de D−1, a de 7 dias, o pico e a mesma hora de D−1) somadas a uma versão anterior do modelo da solar do NE perderam CRPS −0,6 % (−1,2; +0,0) com defasagem 1 e ganharam +0,7 % (−0,1; +1,4) com defasagem 2, placebos entre −0,6 % e +0,1 %; a correlação do resíduo diário com a fração de D−1 foi +0,02. A coluna `cut_frac_last` daqui tem a mesma definição; o **rastro de 30 dias** (`cut_frac_30d`) não estava lá. A expectativa a priori é, portanto, um efeito pequeno ou nulo na solar.
- **H81** (`plan_cut_state.md`): o plano do ONS de D (4 colunas) **não** passou na solar do NE (V contra P +0,29 % [−0,90; +1,56]); passou só na eólica. **H104**: a irradiância medida de D−1 não acrescentou à solar.
- **A produção solar não tem coluna de corte:** `scripts/operational_d1.py` não importa `ons_curtailment` nem `data.cut_features` (este só é usado por `scripts/paper_figures.py`), e a lista de features da solar do NE vem de `operational_d1._multi_frames`. `describe` confere que nenhuma feature de P tem `cut` no nome antes de rodar qualquer braço, senão para.

Consequência, declarada antes: o período foi usado por muitos estudos da solar do NE, e uma variante próxima já falhou nele; o portão G109 é **necessário, nunca suficiente**.

### Hipótese

Na solar do NE, as duas colunas do regime do corte fotovoltaico realizado conhecidas às 13:00 de D (a fração cortada do potencial em D−1 e no rastro D−30..D−1) somadas à receita de produção reduzem o CRPS completo da D+1, e o ganho vem do **corte recente** (os 30 dias antes de D), não do nível do corte de um mês ou de um trimestre antes.

### Série

`ne_sol`, alvo D+1 00 a 23 h, emissão em D 13:00 BRT, tudo em UTC−3. Célula única: **m = 1**, IC de 95 % (o portão exige os três ICs ao mesmo tempo, um teste de interseção-união, sem correção).

### Dados

- **Corte:** os arquivos mensais `RESTRICAO_COFF_FOTOVOLTAICA_AAAA_MM.csv` do ONS em `data/raw/ons_curtailment/` do checkout principal, lidos por `ons_curtailment.load_hourly("sol", …)` (subsistema NE, soma das usinas por hora, potencial = geração + corte). O conjunto do ONS começa em **2024-04** (`ons_curtailment.FIRST_MONTH["sol"]`), e os 31 meses 2024-04..2026-10 já estão no disco (baixados em 2026-10-13): **nenhum mês falta, nenhum download**. Checagem de cobertura feita antes do registro: 22 200 horas de 2024-04-01 00:00 a 2026-10-12 23:00, 925 dias completos (24 horas), nenhum dia incompleto. `describe` grava o sha256 de cada arquivo lido (manifesto em `data/processed/ne_solar_cut/files.json` e um resumo no resultado).
- **Plano do ONS** (só SCV): `plan_cut_state.plan_columns` sobre os arquivos de `plan_cut_state.HIST_DIR` (2024-10-01 em diante), série `ne_sol` com os 105 pontos solares do NE do mapeamento congelado (`plan_cut_state.ne_codes("sol")`, sha256 conferido) e a escala do quadro por dia de emissão, como na H81.
- **Quadro:** o de produção da solar do NE (`recency_weights.ne_world("sol")`).
- **Sem rede:** `NEML_NWP_OFFLINE=1`, `ne_solar_ens.offline` e `standard_metrics._forbid_network`, chamados antes de ler qualquer dado.

### As colunas

`cut_frac_last` e `cut_frac_30d` de `ne_gefs_potential.cut_columns` (H107, sem mudança) sobre o corte fotovoltaico: a fração cortada do potencial no dia D − `lag` e a soma do corte sobre a soma do potencial nos 30 dias que terminam em D − `lag` (NaN se faltar algum dos 30), conferidas por `ons_curtailment.assert_curtailment_point_in_time` com o piso na defasagem de produção (`PUBLICATION_LAG_DAYS` = 1). As colunas valem para as 24 horas-alvo do dia de emissão.

**Início do arquivo e o treino (declarado):** o treino de produção começa nos dias de emissão de 2024-03-01 (`NWP_TRAIN_START`), antes do arquivo. `cut_frac_last` é NaN nas emissões até 2024-04-01 e `cut_frac_30d` até 2024-04-30; nos placebos o NaN vai mais longe (até ~2024-06 em SC1 e ~2024-07 em SC3), e no plano até 2024-09-30. O LightGBM segue o ramo do valor ausente nesses meses de treino. Na janela pontuada (2025-01-01 em diante) as colunas de SC, SC1 e SC3 são finitas por construção; `describe` relata a fração NaN no treino do último ajuste e na janela. A diferença de meses NaN entre SC e os placebos é uma assimetria aceita (1 a 3 meses de treino de ~20 a 31).

**Dia doador dos placebos** (as funções `donor_1` e `donor_3` da H108, sem mudança): SC1: D' = D − 1 mês, ou D − 2 meses se D − D' < 30 dias; SC3: D' = D − 3 meses. O placebo de D recebe as duas colunas **calculadas para o dia de emissão D'** (`ne_points_cut.past_columns`, as mesmas de SC em D', defasagem 1), no treino e na previsão. O dado mais novo lido por um placebo em D é D' − 1 ≤ D − 31 dias, conferido por `assert_curtailment_point_in_time` contra D − 31 dias.

### Braços

- **P** = produção; reproduz o cache `operational_d1_preds_sol_b_mnwp.parquet` **bit a bit** (q0.1, q0.5, q0.9 crus; |Δ| máx. 0, nenhuma linha faltante; `recency_weights.equality_ne`), senão o estudo para.
- **SC** (primário) = P + `cut_frac_last` + `cut_frac_30d` (defasagem 1).
- **SC1** (placebo 1) = P + as duas colunas do doador de SC1.
- **SC3** (placebo 2) = P + as duas colunas do doador de SC3.
- **SCl2** (descritivo, sensibilidade da defasagem de publicação) = SC com defasagem 2.
- **SCV** (descritivo) = SC + as 4 colunas do plano do ONS de D da H81 (`plan_ret_h`, `plan_sin_h`, `plan_sin_dia`, `plan_ser_dia`). **Risco de versão declarado:** o histórico do plano é a versão consolidada; na H81 ~5 % dos arquivos do plano foram regravados depois de começado o dia-alvo, e o corte realizado tem o seu próprio risco de safra (abaixo). SCV não decide nada.

Todos com o treino de produção (`ne_solar_kt.walk_forward_arm` sem fator, que é `operational_d1.walk_forward` bit a bit: refit mensal desde `WARMUP_START`, treino desde `NWP_TRAIN_START` com o corte de observação do mês) e a entrega de produção (`recency_weights.deliver_ne`: calibrador da solar, grade densa de 99 níveis, recorte [0, capacidade SIGA do dia de emissão]), parâmetros de produção.

### H109a: retrospectiva (desenvolvimento, sem veredito)

#### Janela, linhas e métricas

Dias de emissão **2025-01-01..2026-10-12**; linhas pontuadas: as que todos os braços entregam com realizado, intervalo e grade densa finitos, e `clearsky_ghi` > 0 (as horas de sol, `pit_recal.scored_rows`). Métricas de cada braço por `pit_recal.describe_arm` (CRPS completo da grade densa; q50 = mediana da grade), comparações por `ne_solar_kt.compare`.

- **Primária:** ganho relativo do **CRPS completo** de SC contra P, IC 95 % de bloco móvel de 7 dias (`algo_gate.block_skill_ci`, 1000 sorteios, semente 0).
- **Secundárias:** SC contra SC1 e contra SC3; RMSE do q50 de SC contra P (`models.d1.block_bootstrap_skill`); os ganhos em 2025 e em 2026; cobertura do intervalo entregue de 80 %; P(y ≤ q50); desvio máximo do PIT de 10 classes.
- **Descritivas (não decidem):** SC1 e SC3 contra P; SCl2 contra SC; SCV contra SC e contra P; a importância (ganho) das 2 colunas no último ajuste de SC; a fração NaN das colunas no treino e na janela.
- **Métricas padrão contra o ONS (descritivas, a pergunta que motiva):** NMAE e NRMSE do q50 de P, SC, SC1, SC3 e SCV e do `val_previsao` e `val_programado` do ONS em % da capacidade SIGA da data-alvo, só nas horas de sol pontuadas, em todas, com corte e sem corte (corte do NE > 1 % da capacidade; o realizado do dia-alvo, estratificação depois do fato), com IC 95 % das diferenças SC − P, SC − ONS `prog`, P − ONS `prog` e SCV − SC, pelas funções de `standard_metrics.py` (`ne_ons`, `siga_capacity`, `cut_state`, `score`). O `val_programado` sai depois da emissão das 13:00, com informação que a emissão não tem.

#### Portão G109 (vira candidata a sombra?)

Calculado por `scripts/experiments/ne_solar_cut.py --stage describe`, a criar depois do commit deste registro. Vale se, ao mesmo tempo:

1. **CRPS completo contra P:** ganho de SC contra P com limite inferior do IC 95 % > 0;
2. **Placebo do mês anterior:** ganho de CRPS completo de SC contra SC1 com limite inferior do IC 95 % > 0;
3. **Placebo do trimestre anterior:** ganho de CRPS completo de SC contra SC3 com limite inferior do IC 95 % > 0;
4. **2026:** estimativa pontual do ganho de CRPS de SC contra P em 2026-01-01..2026-10-12 ≥ 0 (o IC é reportado);
5. **RMSE do q50:** ganho pontual de SC contra P ≥ 0;
6. **Calibração:** cobertura do intervalo entregue de 80 % de SC em **0,80 ± 0,02** e desvio máximo do PIT de SC ≤ o de P + 0,01;
7. **Igualdade:** P reproduz o cache de produção bit a bit.

Se G109 vale, a variante é **candidata a sombra** `sol_cut` (rótulo máximo; declarar é decisão do Tier 1, depois de medir a pontualidade do arquivo mensal de restrição do ONS em mais dias, que este estudo não mede). Se não vale, fica **descritiva**.

#### Ressalvas declaradas antes

- **Safra do corte:** o ONS reprocessa meses antigos do conjunto de restrição (todo 2024-04..2026-05 em 2026-10-05; `ons_curtailment`, cabeçalho). O estudo vê a versão consolidada; uma emissão ao vivo veria a primeira publicação de D−1. Não é medido aqui.
- **Defasagem de publicação** medida num dia só (D−1 inteiro publicado às 12:07 BRT de D, 2026-10-13): SCl2 descreve a sensibilidade.
- **Placebos e sazonalidade:** SC1 e SC3 também mudam a estação do doador; um ganho de SC contra eles mistura o valor do corte recente com o do mesmo nível sazonal. Aceito, como na H108.
- **Corte e alvo:** o alvo é a geração verificada, já cortada; as colunas descrevem o regime de corte, não o prevêem. A estratificação com/sem corte das métricas padrão usa o corte do dia-alvo, que a emissão não conhece.

### Vazamento: testes exigidos antes de qualquer número

Todos vistos primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_ne_solar_cut.py`:

1. **Doador.** Os doadores são os da H108 (`ne_points_cut.donor_1`, `donor_3`, testados lá à mão); aqui, as colunas de SC1 e SC3 em D são as de SC no dia doador, e corromper o corte a partir de D − 30 dias não as muda; uma versão com o doador a menos de 30 dias de D é apanhada pela guarda de ponto no tempo.
2. **Envenenamento do futuro no walk-forward, tolerância zero.** Num mundo solar sintético, corromper o realizado depois do corte de observação do mês, as features das emissões posteriores ao mês e o corte a partir do último dia de emissão do mês deixa os quantis crus de SC e de SC1 desse mês idênticos; corromper o corte a partir do dia anterior ao último dia de emissão os muda (controle positivo).
3. **A produção fica intacta:** P é `operational_d1.walk_forward` bit a bit, rodar o estudo não altera o quadro, SC é o quadro de produção com `ne_gefs_potential.cut_columns` sem mudança, SCl2 com defasagem 2, SCV com `plan_cut_state.attach` das 4 colunas.
4. **Sem coluna de corte em P:** uma lista de features de P com uma coluna `cut…` faz `describe` parar.
5. **Rede.** `describe` passa pelas guardas sem rede (que recusam toda conexão) antes de ler qualquer dado.

### Família de Holm da promoção (política do ledger, item 6)

A incumbente equivalente é a produção da solar do NE (P). SC só entraria na família de promoção se G109 valesse **e** vencesse P em 2026-01-01..2026-10-12 com IC 95 % > 0 em CRPS completo **e** em RMSE do q50. Relatado, não declarado.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12, inclusive o G109; os descritivos (SC1, SC3, SCl2, SCV, a importância, as métricas contra o ONS); qualquer variante derivada depois de ver o resultado (outras colunas do corte, outra janela do rastro, outro doador, outra defasagem, o corte eólico na solar, o corte e o plano juntos como primário, só as horas de sol nas frações, as usinas): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda `src/`, `config/`, `scripts/shadow*.py`, `train_shadow.py`, workflows, a emissão ou o site. Não declara sombra. Não acessa a rede. Não reajusta nada depois de ver resultado.

### Como rodar (a criar depois do commit deste registro)

```
NEML_NWP_OFFLINE=1 OMP_NUM_THREADS=3 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 .venv/bin/python scripts/experiments/ne_solar_cut.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/ne_solar_cut.py --stage describe` em 2026-10-24. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se SC vira candidata a sombra (portão G109), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do pré-registro (`tests/experiments/test_ne_solar_cut.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número. Caches de NWP lidos como estão (`NEML_NWP_OFFLINE=1`) e toda conexão de rede recusada.

### Insumos e verificações

- Corte fotovoltaico do NE: 31 arquivos mensais (sha256 de cada um em `data/processed/ne_solar_cut/files.json`, sha256 do manifesto `eab14b40b9f8…`), 22200 horas de 2024-04-01 00:00:00-03:00 a 2026-10-12 23:00:00-03:00; nenhum download.
- Plano do ONS: 736 dias de emissão com arquivo válido.
- P contra o cache de produção: 17622 linhas, 0 faltantes, max |Δ| = 0.00e+00 → reproduz. Nenhuma feature de P tem `cut` no nome.
- 7738 horas pontuadas (`clearsky_ghi` > 0) em 646 dias de emissão; 60 features em P, 62 em SC, SC1, SC3 e SCl2, 66 em SCV.
- Fração NaN das colunas novas no treino do último ajuste / na janela: SC (22343 linhas) `cut_frac_last` 2.9 % / 0.00 %, `cut_frac_30d` 6.0 % / 0.00 %; SC1 (22343 linhas) `cut_frac_last` 6.1 % / 0.00 %, `cut_frac_30d` 9.3 % / 0.00 %; SC3 (22343 linhas) `cut_frac_last` 12.6 % / 0.00 %, `cut_frac_30d` 15.9 % / 0.00 %; SCl2 (22343 linhas) `cut_frac_last` 3.0 % / 0.00 %, `cut_frac_30d` 6.1 % / 0.00 %; SCV (22343 linhas) `cut_frac_last` 2.9 % / 0.00 %, `cut_frac_30d` 6.0 % / 0.00 %, `plan_ret_h` 59.5 % / 48.05 %, `plan_sin_h` 22.6 % / 0.31 %, `plan_sin_dia` 22.6 % / 0.31 %, `plan_ser_dia` 22.6 % / 0.31 %.
- Proveniência: código `7f8803dc5595` (script sem alteração local: vale), lightgbm 4.7.0, pandas 3.0.6, numpy 2.5.4, `OMP_NUM_THREADS` = 3.
- Carga média (1, 5, 15 min) no início 3.4, 3.7, 3.7 e no fim 4.5, 4.0, 3.8.

### Braços (CRPS completo em MW; RMSE da mediana da grade em MW; cobertura do intervalo entregue)

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|---|
| P | 495.0 | 937.6 | 0,487 | 0,800 | 0,800 | 2244 | 0,0077 |
| SC | 498.4 | 944.6 | 0,484 | 0,799 | 0,799 | 2269 | 0,0091 |
| SC1 | 496.5 | 935.5 | 0,475 | 0,799 | 0,799 | 2269 | 0,0109 |
| SC3 | 488.5 | 923.9 | 0,482 | 0,799 | 0,799 | 2232 | 0,0106 |
| SCl2 | 501.9 | 954.1 | 0,480 | 0,797 | 0,797 | 2307 | 0,0091 |
| SCV | 495.5 | 934.0 | 0,473 | 0,798 | 0,798 | 2267 | 0,0151 |

| comparação | CRPS (IC 95 %) | RMSE q50 (IC 95 %) | CRPS 2025 (IC 95 %) | CRPS 2026 (IC 95 %) | RMSE 2026 (IC 95 %) |
|---|---|---|---|---|---|
| SC vs P | -0,69 % [-1,81; +0,42] | -0,75 % [-1,91; +0,35] | -0,98 % [-3,05; +0,85] | -0,32 % [-1,51; +0,65] | -0,51 % [-1,70; +0,55] |
| SC vs SC1 | -0,38 % [-1,99; +1,17] | -0,97 % [-2,76; +0,83] | -0,07 % [-2,81; +2,13] | -0,76 % [-2,25; +0,83] | -1,35 % [-3,14; +0,50] |
| SC vs SC3 | -2,03 % [-3,36; -0,51] | -2,25 % [-3,89; -0,45] | -1,47 % [-3,65; +1,02] | -2,74 % [-4,28; -0,98] | -3,66 % [-5,78; -1,41] |
| SC1 vs P | -0,31 % [-1,47; +0,94] | +0,22 % [-1,10; +1,68] | -0,91 % [-2,19; +0,95] | +0,43 % [-1,50; +1,84] | +0,83 % [-1,33; +2,43] |
| SC3 vs P | +1,32 % [+0,04; +2,44] | +1,47 % [-0,05; +2,93] | +0,47 % [-1,23; +1,91] | +2,35 % [+0,38; +3,72] | +3,03 % [+0,72; +4,85] |
| SCl2 vs SC | -0,70 % [-1,74; +0,17] | -1,00 % [-2,21; +0,01] | -1,06 % [-2,45; +0,20] | -0,25 % [-1,61; +0,90] | -0,51 % [-1,98; +0,66] |
| SCV vs SC | +0,59 % [-0,63; +1,86] | +1,12 % [-0,25; +2,45] | -1,15 % [-2,65; +0,27] | +2,73 % [+1,16; +4,68] | +3,54 % [+1,78; +5,68] |
| SCV vs P | -0,10 % [-1,54; +1,34] | +0,38 % [-1,23; +1,98] | -2,15 % [-4,33; -0,30] | +2,42 % [+0,69; +4,30] | +3,05 % [+1,29; +5,22] |

### Portão G109

- 1 SC contra P com IC 95 % > 0: não vale
- 2 SC contra SC1 (mês anterior) com IC 95 % > 0: não vale
- 3 SC contra SC3 (trimestre anterior) com IC 95 % > 0: não vale
- 4 item 6: ganho de SC contra P em 2026 ≥ 0: não vale
- 5 RMSE do q50 de SC contra P ≥ 0: não vale
- 6 cobertura 0,80 ± 0,02 e PIT ≤ P + 0,01: vale
- 7 P bit a bit com o cache: vale

**Resultado de G109:** **não vale** → descritiva. Nada é declarado por este estudo.

<!-- G109 {"family": false, "holds": false, "items": {"1_vs_P": false, "2_month": false, "3_quarter": false, "4_2026": false, "5_rmse": false, "6_calib": true, "7_equality": true}, "label": "descritiva"} -->

### Checagem do item 6 da política (contra a produção, P)

Recorte 2026-01-01..2026-10-12: SC contra P CRPS -0,32 % [-1,51; +0,65], RMSE -0,51 % [-1,70; +0,55]. Entraria na família: não.

### Métricas padrão contra o ONS (descritivas, `standard_metrics.py`, só horas de sol pontuadas)

NMAE e NRMSE do q50 em % da capacidade SIGA da data-alvo; corte = corte do NE > 1 % da capacidade (o realizado do dia-alvo, estratificação depois do fato); diferenças em pontos percentuais com IC 95 % de bloco de 7 dias (negativo = o primeiro erra menos). O `val_programado` sai depois da emissão.

| horas | dias | métrica | P | SC | SC1 | SC3 | SCV | ONS prev | ONS prog | SC − P | SC − prog | P − prog | SCV − SC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| todas | 644 | NMAE | 6,71 [6,41; 7,05] | 6,78 [6,46; 7,14] | 6,72 [6,40; 7,05] | 6,64 [6,32; 6,98] | 6,74 [6,42; 7,07] | 12,67 [11,72; 13,63] | 5,96 [5,70; 6,30] | +0,06 [-0,03; +0,15] | +0,82 [+0,46; +1,09] | +0,76 [+0,40; +1,02] | -0,04 [-0,13; +0,05] |
| todas | 644 | NRMSE | 9,03 [8,58; 9,52] | 9,10 [8,62; 9,59] | 9,01 [8,56; 9,47] | 8,93 [8,44; 9,43] | 9,04 [8,57; 9,52] | 18,22 [16,99; 19,38] | 8,07 [7,68; 8,54] | +0,07 [-0,05; +0,18] | +1,03 [+0,56; +1,41] | +0,96 [+0,50; +1,33] | -0,06 [-0,18; +0,06] |
| com corte | 618 | NMAE | 7,62 [7,23; 8,04] | 7,68 [7,27; 8,13] | 7,60 [7,23; 8,01] | 7,49 [7,11; 7,94] | 7,62 [7,22; 8,07] | 16,17 [15,10; 17,21] | 6,73 [6,38; 7,19] | +0,06 [-0,05; +0,16] | +0,95 [+0,46; +1,35] | +0,89 [+0,40; +1,29] | -0,06 [-0,18; +0,07] |
| com corte | 618 | NRMSE | 9,88 [9,34; 10,47] | 9,96 [9,39; 10,56] | 9,85 [9,34; 10,40] | 9,74 [9,20; 10,36] | 9,88 [9,35; 10,49] | 21,28 [20,04; 22,39] | 8,86 [8,35; 9,45] | +0,08 [-0,06; +0,21] | +1,10 [+0,47; +1,60] | +1,03 [+0,42; +1,52] | -0,08 [-0,22; +0,07] |
| sem corte | 626 | NMAE | 4,45 [3,99; 4,83] | 4,53 [4,07; 4,90] | 4,52 [4,07; 4,87] | 4,50 [4,08; 4,86] | 4,53 [4,08; 4,90] | 3,95 [3,65; 4,26] | 4,02 [3,70; 4,35] | +0,08 [-0,02; +0,17] | +0,51 [+0,24; +0,69] | +0,43 [+0,13; +0,68] | +0,00 [-0,07; +0,09] |
| sem corte | 626 | NRMSE | 6,43 [5,89; 6,85] | 6,47 [5,93; 6,83] | 6,48 [5,93; 6,84] | 6,47 [5,97; 6,86] | 6,49 [5,96; 6,87] | 5,52 [5,15; 5,90] | 5,64 [5,24; 6,05] | +0,04 [-0,15; +0,18] | +0,83 [+0,45; +1,07] | +0,79 [+0,33; +1,15] | +0,02 [-0,08; +0,16] |

Horas por estado de corte: com 5518, sem 2220, sem dado 0.

### Descritivas (não decidem)

Importância (ganho, três quantis) no último ajuste de SC (mês 2026-10-01, 62 colunas): `cut_frac_last` 0.2 % (posição 19), `cut_frac_30d` 1.8 % (posição 7); as oito maiores: `same_hour_d1` 74.4 %, `nwp_ifs_shortwave_radiation_next_juazeiro` 3.8 %, `nwp_icon_shortwave_radiation_next_juazeiro` 3.7 %, `clearsky_ghi` 3.5 %, `same_hour_d7` 2.7 %, `nwp_ifs_shortwave_radiation_next_caetite` 1.9 %, `cut_frac_30d` 1.8 %, `doy_sin` 1.2 %.

Ganho pontual de SC contra P por ano: 2025 -0,98 %, 2026 -0,32 %.

### Leitura e ressalvas (escritas depois dos números; não decidem)

- **2ª execução** byte a byte igual (o documento, salvo a linha da carga, e `gate.json`). P reproduz os números de P da H104 (CRPS 495,0 MW, RMSE 937,6 MW; NMAE 7,62 % com corte e 4,45 % sem corte) e da H89.
- **O resultado da eólica não passa para a solar.** SC perde de P no período (−0,69 % [−1,81; +0,42]), em 2025 e em 2026, e no NMAE de todos os estados; isso repete o `curtailment_d1.py` (−0,6 % com a fração de D−1, defasagem 1), agora com o rastro de 30 dias. O LightGBM usa `cut_frac_30d` (1,8 % do ganho, 7ª posição), mas a coluna não melhora a previsão: na solar o corte de D+1 não se prevê pelo regime recente, como já se lia na correlação +0,02 entre o resíduo diário e a fração de D−1.
- **O melhor braço é um placebo.** SC3 (as colunas de três meses antes) vence P por +1,32 % [+0,04; +2,44], e SC contra SC3 dá −2,03 % [−3,36; −0,51]. É descritivo, uma de 8 comparações sem correção com limite inferior a 0,04 pp de zero, e SC3 treina com mais linhas NaN (12,6 % e 15,9 % contra 2,9 % e 6,0 % de SC). A leitura mais simples é ruído ou nível sazonal, não o regime recente. Se valer a pena, é **outro registro** (um nível de corte defasado como coluna, com placebo próprio).
- **Defasagem 2** piora SC (SCl2 contra SC −0,70 % [−1,74; +0,17]).
- **SCV** (corte + plano de D): +0,59 % [−0,63; +1,86] contra SC no período, com sinais opostos por ano (2025 −1,15 %, 2026 +2,73 % [+1,16; +4,68]). É descritivo, tem o risco de versão do plano e não muda a leitura da H81 na solar.
- **A distância para o ONS fica igual:** com corte, NMAE de SC 7,68 % contra 6,73 % do `prog`; sem corte, 4,53 % contra 3,95 % (`prev`) e 4,02 % (`prog`).

## Desvio do pré-registro

Escrito em 2026-10-24, **antes** de qualquer número desta hipótese (nenhum braço rodou com dado real). A seção "## Pré-registro" não muda (sha256 `90fb391c8693…b15f63`). São leituras que o texto deixou ao código; nenhuma muda o método, os braços, as métricas ou o portão.

1. **Ordem.** `describe` roda P sozinho, confere a igualdade com o cache e só então roda os outros cinco braços (se P não reproduz, nada mais roda).
2. **Testes acrescentados** além dos exigidos: as colunas de SC são finitas a partir do 31º dia do arquivo e NaN no primeiro dia de emissão (sem preenchimento); o walk-forward de SC é `operational_d1.walk_forward` sobre o quadro de SC bit a bit; SCV sem as colunas do plano é recusado.
3. **Mutantes** (cada um deixa `tests/experiments/test_ne_solar_cut.py` vermelho; o código foi restaurado depois, 13 testes verdes): M1 SC1 com as colunas do próprio SC (1 falha); M2 SC3 a um mês (1); M3 SC lendo o dia D como D−1 (3); M4 P treinado no quadro de SC (1); M5 SCV sem o plano (1); M6 SCl2 com defasagem 1 (1); M7 sem a checagem de colunas de corte em P (1); M8 item 2 do portão contra P (1); M9 `describe` sem a guarda de rede (1).
