# Eólica do NE com o potencial previsto pelo GEFS de longo histórico e o regime do corte (H107)

## Pré-registro

Escrito em 2026-10-24 **antes** de qualquer código de estudo e de qualquer número desta hipótese. Antes do congelamento só se fez leitura de código e de documentos (`scripts/experiments/ne_gefs_premodel.py` e `docs/results/ne_gefs_premodel.md`, H105, com o resultado; `src/data/sources/ons_curtailment.py`; `scripts/experiments/ne_wind_union.py`, `ne_points_reg.py`; `docs/results/potential_target.md`, H16/H17) e duas listagens de arquivos: os de `data/raw/ons_curtailment/` (os mensais da eólica de 2024-02 a 2026-10, ~34 MB cada; os de 2021-10 a 2024-01 não estão no disco) e os de `data/raw/gefs/runs/` (a H105). Nenhum corte foi lido, nenhum modelo foi ajustado com o potencial e nenhum número de nenhum braço abaixo existe. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo, com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** com a linha do ledger (item 7), antes do código. Regra do sha256 do texto: da linha `## Pré-registro` até a linha anterior à primeira linha que começa por `## Resultado` ou por `## Desvio do pré-registro` (ou o fim do arquivo), sem as quebras de linha finais (`algo_gate.prereg_sha`).

O estudo tem uma só parte, **H107a**, retrospectiva e de desenvolvimento, que decide só se a variante vira **candidata a sombra**. Este estudo não declara nada.

### Origem da hipótese, e o que ela já viu

- **H105** (`ne_gefs_premodel.md`): um pré-modelo LightGBM só com o GEFS (média dos membros do vento a 100 m nos três sítios e o calendário), treinado em 2021–2023 no **realizado** e congelado, somado à produção, não passou (G contra P −0,33 %); as colunas dele foram muito usadas (~30 % do ganho do último ajuste) e o efeito se dividiu: nas horas **sem** corte, G erra menos que P (NMAE −0,26 pp [−0,50; −0,00]); nas horas **com** corte, erra mais (+0,15 pp). A leitura da H105 indicou este registro: usar o pré-modelo como previsão do **potencial** (sem corte) e dar ao modelo um sinal do **regime do corte**.
- **O corte de 2021–2023 não foi nulo.** O conjunto de restrição do ONS (`restricao_coff_eolica`) começa em 2021-10 (`ons_curtailment.FIRST_MONTH`), e o corte no NE cresceu a partir de 2023. Por isso o alvo do pré-modelo é o **potencial** observado (realizado + corte), e o treino fica restrito às horas em que o corte é conhecido.
- **Já visto, e que esta hipótese não repete:** H16/H17 (`potential_target.md`): potencial e estado do corte nas **usinas**, não no NE agregado; o estado do corte como coluna (variante d) passou nas usinas, frágil. No NE agregado, um modelo com o estado do corte (`curtailment_d1.py`, sem documento próprio) não foi promovido porque o placebo reproduzia o ganho (`potential_target.md`, citado no ledger). Por isso o portão daqui exige que o potencial do GEFS acrescente **além** do estado do corte sozinho (o braço AC).
- **A base é a receita A da H50** (`ne_points`), a melhor da eólica do NE no desenvolvimento (H97, H101, H103).

Consequência, declarada antes: o período foi usado por muitos estudos da eólica do NE; o portão G107 é **necessário, nunca suficiente**.

### Hipótese

Na eólica do NE, somar à receita A (produção + os 9 índices da H50) a mediana do potencial previsto por um pré-modelo do GEFS treinado em 2021-10..2023-12 no potencial observado, e duas colunas do regime do corte conhecidas às 13:00 de D (o corte de D−1 e o rastro de 30 dias), reduz o CRPS completo da D+1 contra A, com informação do próprio dia (placebo) e além do estado do corte sozinho.

### Série

`ne_eol`, alvo D+1 00 a 23 h, emissão em D 13:00 BRT, tudo em UTC−3. Célula única: **m = 1**, IC de 95 %.

### Dados

- **GEFS:** as corridas já gravadas pela H105 em `data/raw/gefs/runs/` (corrida das 00 UTC de D, prazos 27..51 h, 31 membros); as colunas `gefs_ws_fortaleza`, `gefs_ws_mossoro` e `gefs_ws_caetite` são as de `ne_gefs_premodel.gefs_features` (média dos membros da velocidade, interpolada no tempo membro a membro), sem mudança.
- **Corte:** os arquivos mensais `RESTRICAO_COFF_EOLICA_AAAA_MM.csv` do ONS (bucket público, `ons_curtailment.download_month`), de **2021-10** a 2026-10; os de 2021-10 a 2024-01, que faltam no disco, são baixados uma vez pelo estágio `fetch` deste estudo para `data/raw/ons_curtailment/` do checkout principal, com o sha256 de cada arquivo, o tamanho e a hora do download gravados num manifesto; só o ONS é lido, e qualquer conexão a um host do Open-Meteo é recusada. O corte horário do NE é `ons_curtailment.hourly_curtailment` (soma das usinas por meia hora, média das duas meias horas de cada hora; `cut_mw`, `potential_mw`, `cut_frac`).
- **Quadros:** para o pré-modelo, o quadro de produção da eólica do NE (`recency_weights.ne_world`, que tem linhas desde 2019 com o realizado `y`, o `scale` e o calendário); para os braços, o quadro dos pontos da H50 (`ne_wind_union.points_frame`), como na H101 e na H103.
- **Sem rede nos estágios com números:** `NEML_NWP_OFFLINE=1`, `ne_solar_ens.offline` e `standard_metrics._forbid_network`.

### O pré-modelo do potencial (um, ajustado uma vez e congelado; parâmetros livres escolhidos com dados: 0)

- **Alvo:** o potencial observado da hora-alvo, `y_pot = y + cut_mw` (o realizado do ONS de produção mais o corte horário do NE do conjunto de restrição), dividido pelo `scale` da linha (a normalização de produção).
- **Features:** as do pré-modelo eólico da H105 (`ne_gefs_premodel.PRE_FEATS["eol"]`: `hour`, `doy_sin`, `doy_cos` e as três `gefs_ws_*`).
- **Modelo:** `models.d1.D1QuantileModel` com `_PARAMS`, sem parada antecipada (o da H105).
- **Linhas de treino:** as do quadro de produção com `issue_date` em **2021-10-01..2023-12-30**, `target_time` ≤ **2023-12-31 23:00 BRT**, `y` finito, o corte da hora-alvo conhecido (hora completa no conjunto de restrição), `scale` > 0 e as três `gefs_ws_*` finitas. Nenhum rótulo de 2024 ou depois.
- **Coluna:** `gefs_pot_q50` = a mediana prevista dividida pelo `scale` da linha, em toda linha do quadro dos pontos; NaN onde faltar o GEFS.

### As colunas do regime do corte (conhecidas às 13:00 de D)

Com a defasagem de publicação de produção `ons_curtailment.PUBLICATION_LAG_DAYS` = 1 (o dia D−1 inteiro está publicado às 12:07 BRT de D, medido em 2026-10-13), sobre a tabela diária de `ons_curtailment` (dias com as 24 horas):

- `cut_frac_last`: a fração cortada do potencial no dia D−1 (`ons_curtailment.curtailment_features`, a coluna de mesmo nome);
- `cut_frac_30d`: a mesma fração somada nos 30 dias D−30..D−1 (soma do corte sobre a soma do potencial; NaN se faltar algum dos 30 dias).

O mais novo dado lido por qualquer das duas é D−1 23:00, conferido por `ons_curtailment.assert_curtailment_point_in_time`, que para o estudo se for violado.

### Braços

- **P** = produção (alinhamento e descritivas); reproduz o cache de produção bit a bit, senão o estudo para.
- **A** = a receita da H50; reproduz `operational_d1_preds_points_A.parquet` bit a bit, senão o estudo para.
- **AC** (controle: só o regime do corte) = A + `cut_frac_last` + `cut_frac_30d`.
- **AG** = A + `gefs_pot_q50` + `cut_frac_last` + `cut_frac_30d` (o braço **primário**).
- **AGp** (placebo) = AG com as 3 colunas novas de um dia de emissão doador do mesmo mês-calendário (`sol_twostage.placebo_days`, semente 0, as 3 colunas e as 24 horas de um dia juntas), no treino e na previsão.
- **AGl2** (descritivo, sensibilidade da defasagem) = AG com as duas colunas do corte lidas com `lag_days` = 2 (o dia mais novo é D−2): a defasagem de publicação foi medida num dia só.

Todos com o treino, o calibrador e o recorte de produção (`operational_d1.walk_forward`, refit mensal desde `NWP_TRAIN_START`, `ne_ifs_ens.deliver`).

### H107a: retrospectiva (desenvolvimento, sem veredito)

#### Janela, linhas e métricas

Dias de emissão **2025-01-01..2026-10-12**; linhas pontuadas: as que todos os braços entregam com realizado, q50, intervalo e grade densa finitos (`ne_wind_union.align`).

- **Primária:** ganho relativo do **CRPS completo** de AG contra A, IC 95 % de bloco móvel de 7 dias (`algo_gate.block_skill_ci`, 1000 sorteios, semente 0).
- **Secundárias:** AG contra AGp e contra AC; RMSE do q50 de AG contra A; por ano; cobertura do intervalo entregue de 80 %; P(y ≤ q50); desvio máximo do PIT de 10 classes.
- **Descritivas (não decidem):** AC contra A; AGl2 contra AG e contra A; todos contra P; o pré-modelo sozinho como previsão do potencial nas linhas pontuadas (RMSE da mediana contra `y_pot` e contra `y`, em MW); a importância das 3 colunas no último ajuste de AG; o número de linhas do treino do pré-modelo e a fração de horas de 2021-10..2023-12 com corte > 1 % do potencial; o manifesto do download; NMAE e NRMSE do q50 de P, A, AC e AG e do `val_programado` do ONS em % da capacidade SIGA da data-alvo, em todas as horas e por estado de corte, com IC 95 % das diferenças AG − A e AG − ONS, pelas funções de `standard_metrics.py` (o `val_programado` sai ~7 h depois da emissão; o estado de corte é o realizado do dia-alvo, estratificação depois do fato).

#### Portão G107 (vira candidata a sombra?)

Calculado por `scripts/experiments/ne_gefs_potential.py --stage describe`, a criar depois do commit deste registro. Vale se, ao mesmo tempo:

1. **CRPS completo contra A:** ganho de AG contra A com limite inferior do IC 95 % > 0;
2. **Placebo:** ganho de CRPS completo de AG contra AGp com limite inferior do IC 95 % > 0;
3. **Além do estado do corte:** ganho de CRPS completo de AG contra AC com limite inferior do IC 95 % > 0;
4. **2026 (item 6 da política):** estimativa pontual do ganho de CRPS de AG contra A em 2026-01-01..2026-10-12 ≥ 0 (o IC é reportado);
5. **RMSE do q50:** ganho pontual de AG contra A ≥ 0;
6. **Calibração:** cobertura do intervalo entregue de 80 % de AG em **0,80 ± 0,02** e desvio máximo do PIT de AG ≤ o de A + 0,01;
7. **Igualdade:** P e A reproduzem as gravações bit a bit.

Se G107 vale, a variante é **candidata a sombra** `ne_points_gefs_pot` (rótulo máximo; declarar é decisão do Tier 1, depois de medir a pontualidade da corrida de 00 UTC do GEFS antes das 13:00 BRT, que este estudo não mede). Se não vale, fica **descritiva**.

#### Ressalvas declaradas antes

- **Safra do corte:** o ONS reprocessa meses antigos do conjunto de restrição (todo 2024-04..2026-05 em 2026-10-05); o estudo vê a versão consolidada, e uma emissão ao vivo veria a primeira publicação (`ons_curtailment`, cabeçalho). Isso afeta as duas colunas do corte e o alvo do pré-modelo; a diferença não é medida aqui.
- **Defasagem de publicação** medida num dia só: o braço AGl2 descreve a sensibilidade.

### Vazamento: testes exigidos antes de qualquer número

Todos vistos primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_ne_gefs_potential.py`:

1. **O pré-modelo não vê 2024.** Corromper todo `y` e todo corte com `target_time` ≥ 2024-01-01 e todo o GEFS das emissões ≥ 2024-01-01 deixa o pré-modelo (as árvores) e as suas previsões sobre o quadro limpo **idênticos**; uma versão que treina até o fim do quadro é apanhada.
2. **O alvo é o potencial.** O rótulo do pré-modelo é `y + cut_mw` da hora-alvo, conferido à mão; horas sem o corte ficam fora do treino.
3. **As colunas do corte são do ponto no tempo.** As de D usam só dias ≤ D−1 (≤ D−2 em AGl2); corromper o corte do dia D em diante não muda nada até D; uma versão com `lag_days` = 0 é apanhada pela guarda de ponto no tempo; `cut_frac_30d` bate com a soma à mão dos 30 dias.
4. **Envenenamento do futuro no walk-forward, tolerância zero.** Corromper o realizado depois do corte do mês, o NWP, os índices, o GEFS e o corte posteriores deixa os quantis de AG (brutos, intervalo e grade densa) de todos os dias de emissão até D idênticos; corromper a partir de D−2 os muda.
5. **Placebo.** AGp move só as 3 colunas novas, dias inteiros dentro do mês; o resto fica idêntico.
6. **A produção fica intacta:** P é `operational_d1.walk_forward` bit a bit; rodar o estudo não altera os quadros.
7. **Rede.** `describe` recusa qualquer conexão; `fetch` só lê o ONS e recusa os hosts do Open-Meteo.

### Família de Holm da promoção (política do ledger, item 6)

A incumbente equivalente é a sombra **`ne_points`** (A). AG só entraria na família de promoção se G107 valesse **e** vencesse A em 2026-01-01..2026-10-12 com IC 95 % > 0 em CRPS completo **e** em RMSE do q50. Relatado, não declarado.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12, inclusive o G107; os descritivos; qualquer variante derivada depois de ver o resultado (os quantis q10/q90 do potencial, outras colunas do corte, outra janela do rastro, o plano do ONS junto, o potencial como alvo da D+1, o pré-modelo refeito, outro período de treino, a solar, as usinas): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda `src/`, `config/`, workflows, a emissão ou o site. Não declara sombra. Não acessa a rede fora do estágio `fetch` e do ONS. Não reajusta nada depois de ver resultado.

### Como rodar (a criar depois do commit deste registro)

```
PYTHONPATH=src:scripts:scripts/experiments nice -n 15 python scripts/experiments/ne_gefs_potential.py --stage fetch
NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 python scripts/experiments/ne_gefs_potential.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/ne_gefs_potential.py --stage describe` em 2026-10-24. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a variante vira candidata a sombra (portão G107), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do pré-registro (`tests/experiments/test_ne_gefs_potential.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número. Caches de NWP lidos como estão e toda conexão recusada.

Insumos: o quadro de produção e o dos pontos da H50 (22631 linhas), o realizado até 2026-10-12 23:00:00-03:00, o GEFS da H105 (2123 corridas), o corte do ONS de 2021-10-01 00:00:00-03:00 a 2026-10-12 23:00:00-03:00 (manifesto do download: 28 meses baixados, 911 MB), a capacidade SIGA e o calibrador de produção. Load médio de 1 / 5 / 15 min no início e no fim: [4.06, 5.28, 4.99] / [6.36, 6.04, 5.4].

### Verificações

- **Igualdade:** P contra o cache de produção 17622 linhas, |Δ| máx. 0.00e+00; A contra `operational_d1_preds_points_A.parquet` 17622 linhas, |Δ| máx. 0.00e+00 → reproduzem.
- **Pré-modelo do potencial:** 19704 linhas de treino em 821 dias de emissão, alvos 2021-10-02 00:00:00-03:00..2023-12-31 23:00:00-03:00; horas de treino com corte > 1 % do potencial: 16.4 %. Sozinho, nas horas pontuadas (15414): RMSE da mediana contra o potencial 3222 MW (viés -1610 MW), contra o realizado 3762 MW.
- Horas pontuadas: 15414 em 646 dias (2025-01-01..2026-10-11), as mesmas em todos os braços.

### Braços

| braço | CRPS (MW) | RMSE q50 (MW) | cobertura 80 % | largura (MW) | P(y ≤ q50) | PIT |
|---|---|---|---|---|---|---|
| P | 1121.7 | 2106.9 | 0.803 | 5032 | 0.614 | 0.0380 |
| A | 994.4 | 1918.0 | 0.799 | 4376 | 0.623 | 0.0408 |
| AC | 960.5 | 1812.9 | 0.799 | 4285 | 0.587 | 0.0271 |
| AG | 977.7 | 1840.9 | 0.802 | 4464 | 0.586 | 0.0292 |
| AGp | 979.6 | 1870.2 | 0.799 | 4359 | 0.602 | 0.0295 |
| AGl2 | 982.0 | 1855.0 | 0.800 | 4432 | 0.594 | 0.0331 |

| comparação | CRPS (IC 95 %) | RMSE q50 | CRPS 2025 | CRPS 2026 |
|---|---|---|---|---|
| AG vs A | +1.67 % [-0.14; +3.45] | +4.02 % [+2.01; +6.20] | +0.84 % [-0.94; +3.08] | +2.87 % [-0.05; +5.84] |
| AG vs AGp | +0.19 % [-1.42; +1.95] | +1.57 % [-0.13; +3.47] | -0.37 % [-2.51; +1.72] | +0.99 % [-1.26; +3.70] |
| AG vs AC | -1.80 % [-3.50; -0.28] | -1.54 % [-3.41; +0.30] | -1.48 % [-3.31; +0.47] | -2.27 % [-4.78; +0.53] |
| AC vs A | +3.41 % [+2.16; +4.74] | +5.48 % [+3.97; +6.98] | +2.29 % [+0.65; +3.82] | +5.03 % [+3.11; +6.81] |
| AGp vs A | +1.49 % [+0.49; +2.46] | +2.49 % [+1.32; +3.61] | +1.21 % [+0.07; +2.54] | +1.90 % [+0.13; +3.42] |
| AGl2 vs AG | -0.43 % [-1.29; +0.50] | -0.77 % [-1.66; +0.17] | +0.05 % [-1.03; +1.11] | -1.15 % [-2.65; +0.49] |
| AGl2 vs A | +1.25 % [-0.38; +3.06] | +3.28 % [+1.52; +5.24] | +0.89 % [-0.94; +2.91] | +1.76 % [-1.14; +4.48] |
| A vs P | +11.35 % [+6.12; +15.47] | +8.97 % [+3.04; +13.93] | +10.56 % [+2.75; +16.77] | +12.47 % [+7.18; +17.42] |
| AG vs P | +12.84 % [+8.16; +16.77] | +12.62 % [+7.01; +17.34] | +11.32 % [+4.63; +17.29] | +14.98 % [+10.39; +19.00] |

### Portão G107

1 AG contra A com IC 95 % > 0 **não vale**; 2 AG contra AGp com IC 95 % > 0 **não vale**; 3 AG contra AC com IC 95 % > 0 **não vale**; 4 2026 contra A pontual ≥ 0 vale; 5 RMSE do q50 contra A ≥ 0 vale; 6 cobertura 0,80 ± 0,02 e PIT ≤ A + 0,01 vale; 7 igualdade (P e A) vale.

**Resultado de G107:** **não vale**: a variante fica **descritiva**.

<!-- G107 {"family": false, "holds": false, "items": {"1_crps": false, "2_placebo": false, "3_over_cut": false, "4_2026": true, "5_rmse": true, "6_calib": true, "7_equality": true}} -->

### Checagem do item 6 da política (contra a `ne_points`, A)

Recorte 2026-01-01..2026-10-12 (281 dias): AG contra A CRPS +2.87 % [-0.05; +5.84], RMSE +4.44 % [+0.68; +8.05] → não entra na família.

### Métricas padrão contra o ONS (descritivas, `standard_metrics.py`)

NMAE do q50 em % da capacidade SIGA da data-alvo; corte = corte do NE > 1 % da capacidade (o realizado do dia-alvo, estratificação depois do fato); diferenças em pontos percentuais com IC 95 % de bloco de 7 dias (negativo = o primeiro erra menos). O `val_programado` sai ~7 h depois da emissão das 13:00.

| horas | n horas (dias) | NMAE P | NMAE A | NMAE AC | NMAE AG | NMAE ONS prog | AG − A | AC − A | AG − ONS |
|---|---|---|---|---|---|---|---|---|---|
| todas | 15366 (644) | 5.08 % | 4.57 % | 4.35 % | 4.38 % | 3.61 % | -0.19 pp [-0.29; -0.10] | -0.23 pp [-0.31; -0.15] | +0.78 pp [+0.47; +1.11] |
| com corte | 10440 (602) | 4.82 % | 4.71 % | 4.45 % | 4.49 % | 3.24 % | -0.22 pp [-0.32; -0.11] | -0.26 pp [-0.35; -0.18] | +1.25 pp [+0.90; +1.67] |
| sem corte | 4926 (461) | 5.64 % | 4.30 % | 4.13 % | 4.16 % | 4.40 % | -0.13 pp [-0.32; +0.03] | -0.16 pp [-0.28; -0.06] | -0.24 pp [-0.50; +0.05] |

### Descritivas (não decidem)

Importância no último ajuste de AG (mês 2026-10-01, 72 colunas): `gefs_pot_q50` 15.4 % (posição 1), `cut_frac_last` 2.5 % (posição 10), `cut_frac_30d` 2.8 % (posição 8); as oito maiores: `gefs_pot_q50` 15.4 %, `same_hour_d1` 15.0 %, `nwp_ifs_wind_speed_100m_idx_s` 8.0 %, `nwp_ifs_wind_speed_100m_idx_n` 4.1 %, `same_hour_d7` 3.7 %, `dow` 3.4 %, `doy_sin` 3.0 %, `cut_frac_30d` 2.8 %.

## Desvio do pré-registro

Escrito em 2026-10-24, **antes** de qualquer número desta hipótese (nenhum arquivo do ONS de 2021-10..2024-01 foi baixado, nenhum pré-modelo foi ajustado com dado real e nenhum braço rodou). A seção "## Pré-registro" não muda (sha256 `da82b18a31ab…687bd6`). São leituras que o texto deixou ao código; nenhuma muda o método, os braços, as métricas ou o portão.

1. **Teste 3, "uma versão com `lag_days` = 0 é apanhada pela guarda".** `ons_curtailment.assert_curtailment_point_in_time` mede o dado mais novo contra a defasagem que recebe; chamada com `lag_days` = 0, aceita o próprio dia D. Por isso `cut_columns` passa à guarda `max(lag_days, ons_curtailment.PUBLICATION_LAG_DAYS)`: nenhuma leitura mais nova que a defasagem de produção passa, qualquer que seja o `lag_days` pedido (AGl2, com 2, fica conferido contra 2). O controle vermelho chama `cut_columns` com `lag_days` = 0 e exige `LeakageError`.
2. **Teste 1 nos dados sintéticos.** Os testes trocam a janela do pré-modelo por 2024-04-01..2024-08-30 (rótulos ≤ 2024-08-31 23:00) e envenenam a partir de 2024-09-01; o envenenamento de 2024 em diante do texto é o mesmo teste sobre a janela real.
3. **Mutantes** (cada um deixa `tests/experiments/test_ne_gefs_potential.py` vermelho; o código foi restaurado depois, 12 testes verdes): M1 a guarda sem o piso da defasagem de produção (1 falha); M2 o potencial igual ao realizado (2); M3 o pré-modelo treinado no realizado (1); M4 o rastro de 30 dias terminando em D (4); M5 AG com `lag_days` = 0 (3); M6 a janela do pré-modelo sem os dois limites superiores, emissão e alvo (3). Tirar só um dos dois limites não é apanhado: com a D+1, emissão ≤ 2023-12-30 já implica alvo ≤ 2023-12-31 23:00 e vice-versa; os dois ficam como travas redundantes.
