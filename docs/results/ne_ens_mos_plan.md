# Eólica do NE com a curva membro a membro do IFS ENS e o plano de corte do ONS juntos (H96)

## Pré-registro

Escrito em 2026-10-24 **antes** de qualquer código de estudo e de qualquer número desta hipótese. Antes do congelamento só se fez leitura de código e de documentos: `scripts/experiments/ne_ens_members.py` (H90), `scripts/experiments/ne_wind_combo.py` (H82), `scripts/experiments/plan_cut_state.py` (H81), `scripts/experiments/standard_metrics.py` (H89) e os documentos `ne_ens_members.md`, `ne_wind_combo.md` e `standard_metrics.md`. Os números dessas hipóteses já publicados nos documentos foram vistos (abaixo); nenhum modelo com as 5 colunas `mos_*` e as 4 colunas do plano juntas foi ajustado, e nenhum número dessa combinação foi calculado. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo (`scripts/shadow.py scoreboard`), com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** com a linha do ledger (item 7), antes do código. Regra do sha256 do texto: da linha `## Pré-registro` até a linha anterior à primeira linha que começa por `## Resultado` ou por `## Desvio do pré-registro` (ou o fim do arquivo), sem as quebras de linha finais (`algo_gate.prereg_sha`).

O estudo tem uma só parte, **H96a**, retrospectiva e de desenvolvimento, que decide só se a variante vira **candidata a sombra**. Uma sombra prospectiva pediria a sua própria declaração e o seu próprio registro, por quem a declara (Tier 1); este estudo não declara nada.

### Origem da hipótese, e o que ela já viu

As três fontes de informação que passaram sozinhas no desenvolvimento da eólica do NE, e o que já se viu delas (números dos documentos, período 2025-01-01..2026-10-12, CRPS completo):

- **H76** (`ne_ifs_ens.md`): os 12 momentos do vento do IFS ENS, E contra P +2,04 %.
- **H81** (`plan_cut_state.md`): as 4 colunas do plano de corte do ONS para o dia D, V contra P +2,57 %.
- **H82** (`ne_wind_combo.md`): as 16 juntas, EV contra P +4,96 %, quase aditivo.
- **H90** (`ne_ens_members.md`): a curva de potência membro a membro (5 colunas `mos_*`) somada às 12, EG contra P +5,18 %, EG contra E +3,20 %, EG contra o placebo das `mos_*` +2,48 %.
- **H89** (`standard_metrics.md`) e a conferência da sessão 0f sobre os braços da H90: em NMAE (% da capacidade), nas horas com corte do NE a produção fica em 4,82 %, EG em 4,68 % e o `val_programado` do ONS em 3,24 %; nas horas sem corte, 5,64 %, 5,03 % e 4,40 %. A maior distância que sobra está nas horas com corte, e a curva membro a membro é meteorologia: o plano de corte é a fonte que carrega o corte.

A pergunta é se a meteorologia da curva (H90) e o corte do plano (H81) são complementares, como a H82 mostrou para os momentos e o plano. Consequência, declarada antes: as quatro hipóteses usaram este mesmo período e a H82 já combinou duas das fontes; o portão G96 é **necessário, nunca suficiente**, e por isso exige vencer as duas combinações de duas fontes, EG e EV, e os dois placebos.

### Hipótese

Na eólica do NE, somar as 4 colunas do plano de corte do ONS de D (H81) à variante EG da H90 (receita de produção + as 12 colunas da H76 + as 5 `mos_*`) reduz o CRPS completo da D+1 contra EG **e** contra EV (H82), com informação do próprio dia nas duas fontes (placebos).

### Série

`ne_eol` (eólica agregada do NE, `ons_hourly`), alvo D+1 00 a 23 h, emissão em D 13:00 BRT. Tudo em UTC−3. A solar e as usinas ficam **fora**. Célula única: **m = 1**, IC de 95 %.

### Dados e colunas (todas reusadas, nenhuma reescrita)

- **As 12 do IFS ENS:** `ne_ifs_ens.ens_features` sobre `ne_ifs_ens.member_speeds` (corrida das 00 UTC de D, `data/raw/ifs_ens/runs/`), como na H76a, na H82a e na H90a.
- **As 5 `mos_*`:** `ne_ens_members.month_columns`, exatamente como na H90a (a mesma curva, os mesmos parâmetros, o mesmo ajuste cruzado em 5 blocos, refeitos para cada mês M).
- **As 4 do plano:** `plan_cut_state.plan_columns` com a série NE eólica de `ne_wind_combo.real_world` (o plano de D do consolidado `data/raw/ons_programacao/xprev/`, `dat_programacao` = D, mapeamento congelado `config/ons_ne_mapping.csv`), como na H81a e na H82a; dia sem plano válido deixa as 4 NaN.
- **Quadro, calibrador e recorte:** os de produção, como na H90a (`models.d1._PARAMS` sem ajuste, refit mensal walk-forward com `NWP_TRAIN_START` = 2024-03-01, `mondrian_median_aci`, recorte em [0, capacidade SIGA do dia de emissão]).
- **Ordem das colunas no modelo:** as de produção, depois as 12, depois as 5 `mos_*`, depois as 4 do plano.
- **Sem rede:** `NEML_NWP_OFFLINE=1` e `ne_solar_ens.offline` (toda conexão recusada) antes de ler qualquer coisa.

Parâmetros livres escolhidos com dados: **0**.

### Braços

Todos sobre as mesmas linhas.

- **P** = produção; reproduz `operational_d1_preds_eol_b_mnwp.parquet` bit a bit (q0.1, q0.5, q0.9; nenhuma linha faltante), senão o estudo para.
- **EG** = P + 12 + 5 (H90a); reproduz o `arm_EG.parquet` gravado pela H90a (|Δ| máximo de q0.5 = 0 nas linhas em comum), senão o estudo para.
- **EV** = P + 12 + 4 (H82a); reproduz o `arm_EV.parquet` gravado pela H82a (|Δ| máximo de q0.5 = 0 nas linhas em comum), senão o estudo para.
- **EGV** = P + 12 + 5 + 4 (o braço **primário**).
- **EGVp** (placebo do plano) = EGV com as 4 colunas do plano permutadas entre dias de emissão dentro de cada mês-calendário (`sol_twostage.placebo_days`, semente 0, as 24 horas e as 4 colunas de um dia vão juntas do dia doador); as 12 e as 5 não são permutadas.
- **EGVm** (placebo da curva) = EGV com as 5 `mos_*` permutadas do mesmo modo; as 12 e as 4 não são permutadas.

### H96a: retrospectiva (desenvolvimento, sem veredito)

#### Janela, linhas e métricas

Dias de emissão **2025-01-01..2026-10-12**, walk-forward com o refit mensal (nenhum ajuste, nem o da curva, vê o mês que pontua). Linhas pontuadas: as horas com realizado, q50, intervalo entregue e grade densa (99 níveis) finitos em todos os braços.

- **Primária:** ganho relativo do **CRPS completo** (99 níveis, distribuição alinhada e recortada) de EGV contra EG, `1 − CRPS_EGV / CRPS_EG`, IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0; `night_blend.crps_block_skill`).
- **Secundárias:** EGV contra EV, contra EGVp e contra EGVm (CRPS, IC 95 %); ganho do RMSE do q50 de EGV contra EG e contra EV (IC 95 %, `models.d1.block_bootstrap_skill`); os ganhos em 2025 e em 2026 separados; cobertura do intervalo entregue de 80 %; largura; P(y ≤ q50); PIT de 10 classes (desvio máximo para 0,10).
- **Descritivas (não decidem):** EGV, EG, EV e os placebos contra P; o ganho de EGV contra EG por tercil de `plan_sin_dia` nas horas pontuadas; a importância (ganho, somada nos três quantis) das 21 colunas no último ajuste de EGV; o número de dias sem corrida e sem plano.
- **Métricas padrão contra o ONS (descritivas, a pergunta que motiva):** NMAE e NRMSE do q50 de P, EG, EV e EGV e do `val_programado` do ONS em % da capacidade SIGA da data-alvo, nas linhas pontuadas que têm o `val_programado`, em todas as horas e separadas por estado de corte da hora-alvo (com corte: corte do NE > 1 % da capacidade; sem corte: ≤ 1 %), com IC 95 % de bloco de 7 dias das diferenças EGV − ONS e EGV − EG, pelas funções de `standard_metrics.py` (`ne_ons`, `siga_capacity`, `cut_state`, `level_ci`), sem reescrevê-las. Ressalva declarada: o `val_programado` sai cerca de 7 h depois da emissão das 13:00 e carrega informação que a emissão não tem; não é um adversário com a mesma informação.

#### Portão G96 (vira candidata a sombra?)

Calculado por `scripts/experiments/ne_ens_mos_plan.py --stage describe`, a criar depois do commit deste registro. Vale se, ao mesmo tempo:

1. **CRPS completo contra EG:** ganho de EGV contra EG ≥ **1,0 %** (estimativa pontual) **e** limite inferior do IC 95 % > 0;
2. **Acima de EV:** ganho de CRPS completo de EGV contra EV com limite inferior do IC 95 % > 0;
3. **Placebo do plano:** ganho de CRPS completo de EGV contra EGVp com limite inferior do IC 95 % > 0;
4. **Placebo da curva:** ganho de CRPS completo de EGV contra EGVm com limite inferior do IC 95 % > 0;
5. **Estabilidade:** estimativa pontual do ganho de CRPS de EGV contra EG > 0 em 2025 **e** ≥ 0 em 2026, e contra EV ≥ 0 em 2025 **e** em 2026;
6. **RMSE do q50:** ganho pontual de EGV contra EG ≥ 0 **e** contra EV ≥ 0;
7. **Calibração sem piora:** cobertura do intervalo entregue de 80 % de EGV em **0,80 ± 0,03** e desvio máximo do PIT de 10 classes de EGV menor ou igual ao de P mais 0,01;
8. **Igualdade:** P, EG e EV reproduzem o cache e os braços gravados (acima).

Se G96 vale, a variante é **candidata a sombra** `ne_wind_full` (rótulo máximo; declarar é decisão do Tier 1, por commit à parte, com o seu próprio registro prospectivo e as condições de start das fontes ao vivo, as da `ne_ens` e as da `plan_cut_state`, que tem paridade consolidado × cópia ao vivo pendente até ~2026-11-17). Se não vale, fica **descritiva**, nada é emitido. O resultado de G96 é gravado na seção "Resultado", por commit, antes de qualquer declaração.

### Vazamento: testes exigidos antes de qualquer número

O código só pode produzir o portão depois de passarem estes testes, todos verificados primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_ne_ens_mos_plan.py`:

1. **Envenenamento do futuro, tolerância zero, nas três fontes ao mesmo tempo.** Corromper o realizado, todo NWP (determinístico e ensemble) e os planos de dias posteriores ao corte de produção do primeiro dia D de um mês do recorte deve deixar as 21 colunas e os quantis de EGV (brutos, intervalo e grade densa) de todos os dias de emissão até D **idênticos**; envenenar a partir de D−2 deve mudá-los.
2. **Controles vermelhos por fonte.** Uma versão que lê a corrida das 00 UTC de D+1, e outra que lê o plano de D+1, têm de ser apanhadas pelo teste 1.
3. **Junção.** EGV tem exatamente as linhas, a ordem e o índice do quadro de produção, e as colunas de cada fonte são as que o construtor da fonte devolve (bit a bit).
4. **Placebos.** EGVp permuta só as 4 colunas do plano e EGVm só as 5 `mos_*`, dias inteiros dentro do mês; o resto do quadro fica idêntico.
5. **Os modelos não veem o mês pontuado** e **a produção fica intacta:** o P do estudo é `operational_d1.walk_forward` bit a bit, EG é o da H90a e EV o da H82a no mundo sintético, e rodar o estudo não altera o quadro, o ensemble, os planos nem a lista de features.

### Família de Holm (política do ledger, item 6)

Nenhuma das variantes EG e EV é sombra declarada; a sombra declarada mais próxima é a `ne_ens` (E). A variante só entraria na família de promoção se G96 valesse **e** EGV vencesse **EG e EV** no recorte 2026-01-01..2026-10-12 com IC 95 % de bloco de 7 dias > 0 em CRPS completo **e** em RMSE do q50 (quatro limites inferiores > 0; o recorte foi visto pelas H76, H81, H82 e H90, o que é declarado). Entrando, m passaria de 11 a 12 (ou a 13, se a `ne_ens_mos` da H90 já estiver declarada na família); sem isso, fica descritiva. A checagem é reportada; nada é declarado por este estudo.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12, inclusive o G96; os braços contra P, os placebos sozinhos, os recortes por ano e por tercil, a importância e as métricas padrão contra o ONS (descrevem, não decidem); qualquer variante derivada depois de ver o resultado (outra combinação de colunas, outra curva, outra leitura do plano, o plano de D+1 publicado depois, o corte realizado, a solar, as usinas): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda a emissão de produção, a receita, o calibrador nem a faixa servida, nem `src/`, `config/`, workflows ou o site. Não declara sombra. Não baixa dado nem acessa a rede. Não aparece em produto nenhum. Não reajusta nada depois de ver resultado. Não muda `config/eval_protocol.toml`.

### Fora do escopo

A solar do NE e as usinas, o potencial sem corte como alvo, o `val_programado` como feature (sai depois da emissão), a fonte ao vivo de uma eventual sombra.

### Como rodar (a criar depois do commit deste registro)

```
NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts nice -n 15 python scripts/experiments/ne_ens_mos_plan.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/ne_ens_mos_plan.py --stage describe` em 2026-10-24. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a variante vira candidata a sombra (portão G96), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto.

Insumos: o quadro de produção da eólica do NE (GFS + IFS + ICON, caches de NWP lidos offline), o realizado de `data/raw/ons/ne_eol` (até 2026-10-12 23:00:00-03:00), o IFS ENS de `data/raw/ifs_ens/runs/` (935 corridas 00 UTC de 2024-04-01 a 2026-10-22, 51 membros), o plano de corte do ONS do consolidado (`data/raw/ons_programacao/xprev/`, 746 arquivos), a capacidade SIGA do dia de emissão e o calibrador `mondrian_median_aci`. Os testes de vazamento do pré-registro (`tests/experiments/test_ne_ens_mos_plan.py`) passaram, vistos vermelhos antes e verdes depois, antes deste número.

### Verificações

- **Igualdade (item 8), tolerância 0:** P contra o cache de produção: 17622 linhas, 0 faltantes, maior |Δq50| 0.00e+00 MW; EG contra `arm_EG.parquet` da H90a: 17622 linhas em comum, maior |Δq50| 0.00e+00 MW (conf_lo 0.0e+00, conf_hi 0.0e+00); EV contra `arm_EV.parquet` da H82a: 17622 linhas em comum, maior |Δq50| 0.00e+00 MW (conf_lo 0.0e+00, conf_hi 0.0e+00) → reproduzem.
- Horas pontuadas: 15414 em 646 dias de emissão (2025-01-01..2026-10-11), as mesmas nos seis braços.
- Dias da janela sem a corrida do IFS ENS: 0; sem o plano de D: 2; horas pontuadas sem o plano: 48.

### Portão G96

Ganho = 1 − CRPS_braço / CRPS_ref (CRPS completo, 99 níveis, distribuição alinhada e recortada) ou 1 − RMSE_braço / RMSE_ref do q50, IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0). PIT = desvio máximo do histograma de 10 classes para 0,10.

| braço | CRPS (MW) | RMSE q50 (MW) | ganho CRPS vs P | ganho RMSE vs P | cobertura 80 % | largura (MW) | P(y ≤ q50) | PIT |
|---|---|---|---|---|---|---|---|---|
| P | 1121.7 | 2106.9 | — | — | 0.803 | 5032 | 0.614 | 0.0380 |
| EG | 1063.6 | 1979.8 | +5.18 % [+2.91; +7.51] | +6.03 % [+3.53; +8.88] | 0.803 | 4817 | 0.593 | 0.0308 |
| EV | 1066.1 | 1960.4 | +4.96 % [+3.27; +6.81] | +6.95 % [+5.21; +8.80] | 0.803 | 4864 | 0.574 | 0.0272 |
| EGV | 1039.3 | 1909.7 | +7.34 % [+5.18; +9.59] | +9.36 % [+6.92; +11.95] | 0.803 | 4719 | 0.578 | 0.0274 |
| EGVp | 1062.2 | 1958.1 | +5.30 % [+2.95; +7.79] | +7.06 % [+4.46; +9.99] | 0.803 | 4813 | 0.580 | 0.0229 |
| EGVm | 1069.8 | 1964.5 | +4.63 % [+2.90; +6.49] | +6.76 % [+4.98; +8.54] | 0.804 | 4878 | 0.580 | 0.0262 |

EGV contra cada referência (CRPS completo; RMSE do q50), total e por ano:

| referência | CRPS total | RMSE total | CRPS 2025 | CRPS 2026 |
|---|---|---|---|---|
| EG | +2.28 % [+1.20; +3.46] | +3.54 % [+2.22; +4.84] | +2.74 % [+1.10; +4.24] | +1.66 % [+0.23; +3.13] |
| EV | +2.51 % [+0.83; +4.07] | +2.59 % [+0.54; +4.49] | +2.60 % [+0.06; +4.54] | +2.39 % [-0.13; +4.83] |
| EGVp | +2.15 % [+0.99; +3.23] | +2.47 % [+1.32; +3.55] | +2.34 % [+0.63; +3.85] | +1.90 % [+0.50; +3.20] |
| EGVm | +2.85 % [+1.25; +4.46] | +2.79 % [+0.90; +4.85] | +3.54 % [+1.29; +5.39] | +1.89 % [-0.54; +4.41] |
| P | +7.34 % [+5.18; +9.59] | +9.36 % [+6.92; +11.95] | +8.60 % [+5.44; +11.47] | +5.56 % [+2.31; +8.84] |

(365 dias em 2025 e 281 em 2026.)

Itens de EGV: 1 (CRPS contra EG ≥ 1 % e IC > 0) vale; 2 (contra EV com IC > 0) vale; 3 (contra EGVp com IC > 0) vale; 4 (contra EGVm com IC > 0) vale; 5 (contra EG > 0 em 2025 e ≥ 0 em 2026; contra EV ≥ 0 nos dois) vale; 6 (RMSE do q50 contra EG e EV ≥ 0) vale; 7 (cobertura 0,80 ± 0,03 e PIT ≤ P + 0,01) vale; 8 (igualdade) vale.

**Resultado de G96:** **vale**: a variante EGV é **candidata a sombra** `ne_wind_full` (declarar é decisão do Tier 1, por commit à parte, com o seu próprio registro prospectivo e as condições de start das fontes ao vivo).

<!-- G96 {"holds": true, "items": {"1_crps_vs_EG": true, "2_vs_EV": true, "3_placebo_plan": true, "4_placebo_mos": true, "5_years": true, "6_rmse": true, "7_calib": true, "8_equality": true}, "family": false} -->

### Checagem do item 6 da política (família de Holm)

Recorte 2026-01-01..2026-10-12 (281 dias, 6654 horas), EGV contra EG: CRPS +1.66 % [+0.23; +3.13], RMSE +2.89 % [+1.12; +4.53]; contra EV: CRPS +2.39 % [-0.13; +4.83], RMSE +2.36 % [-0.27; +4.99]; contra P (descritivo): CRPS +5.56 % [+2.31; +8.84]. A entrada pede G96 e os quatro limites inferiores > 0; não se cumpre: seria descritiva (`family = false`).

### Métricas padrão contra o ONS (descritivas, `standard_metrics.py`)

NMAE e NRMSE do q50 em % da capacidade SIGA da data-alvo, nas horas pontuadas que têm o `val_programado`; corte = corte do NE na hora-alvo > 1 % da capacidade. Diferenças em pontos percentuais com IC 95 % de bloco de 7 dias (negativo = EGV erra menos). O `val_programado` sai cerca de 7 h depois da emissão das 13:00 e carrega informação que a emissão não tem.

| horas | n horas (dias) | NMAE P | NMAE EG | NMAE EV | NMAE EGV | NMAE ONS prog | EGV − ONS (NMAE) | EGV − EG (NMAE) | NRMSE EGV | NRMSE ONS | EGV − ONS (NRMSE) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| todas | 15366 (644) | 5.08 % | 4.79 % | 4.76 % | 4.66 % | 3.61 % | +1.05 pp [+0.83; +1.27] | -0.13 pp [-0.20; -0.07] | 5.98 % | 4.75 % | +1.23 pp [+0.93; +1.52] |
| com corte | 10440 (602) | 4.82 % | 4.68 % | 4.53 % | 4.47 % | 3.24 % | +1.23 pp [+0.99; +1.49] | -0.21 pp [-0.28; -0.14] | 5.80 % | 4.26 % | +1.54 pp [+1.22; +1.86] |
| sem corte | 4926 (461) | 5.64 % | 5.03 % | 5.25 % | 5.06 % | 4.40 % | +0.65 pp [+0.36; +0.98] | +0.03 pp [-0.05; +0.11] | 6.36 % | 5.67 % | +0.69 pp [+0.29; +1.14] |

Horas por estado de corte nas linhas pontuadas com o ONS: com 10464, sem 4950, sem dado de corte 0 (só entram em "todas").

### Descritivas (não decidem)

Ganho de EGV contra EG por tercil de `plan_sin_dia` nas horas pontuadas (cortes 0.046 e 0.148):

- baixo (216 dias): CRPS +0.68 % [-1.16; +2.26], RMSE +0.59 % [-1.13; +2.16].
- médio (214 dias): CRPS +1.82 % [-0.14; +3.81], RMSE +2.82 % [+0.42; +5.40].
- alto (214 dias): CRPS +4.29 % [+2.20; +6.17], RMSE +6.68 % [+4.53; +8.93].
- sem plano (2 dias): CRPS +6.22 % [+3.05; +8.85], RMSE +8.44 % [-0.37; +14.91].

Aditividade (ganho pontual de CRPS contra P): EG +5.18 %, EV +4.96 %, EGV +7.34 %.

Curva do último mês (2026-10-01): RMSE de `mos_mean` contra `y / scale` dentro da amostra 0.1039, fora da dobra 0.1153.

Importância (ganho, somado nos três quantis) no último ajuste de EGV (mês 2026-10-01, 81 colunas): as 12 do IFS ENS somam 8.5 %, as 5 `mos_*` 44.6 %, as 4 do plano 4.5 %; as oito maiores: `mos_mean` 25.0 %, `mos_p10` 12.2 %, `mos_p50` 4.8 %, `same_hour_d1` 4.0 %, `doy_sin` 3.4 %, `doy_cos` 3.2 %, `dow` 3.2 %, `last_obs` 2.1 %.

## Desvio do pré-registro

Escrito em 2026-10-24, **antes** de qualquer número do portão (o código e os testes só rodaram no mundo sintético da H82), no mesmo commit do código. A seção "## Pré-registro" não muda (sha256 `221ec7f43609…c01a43a`). São leituras que o texto deixou ao código; nenhuma muda o método, as métricas, os braços ou o portão.

1. **Igualdade de EG e EV.** `ne_wind_combo.arm_equality` (a da H82a): q0.5 entregue com tolerância 0 nas linhas (dia de emissão, hora) em comum com o arquivo gravado, e as diferenças de q0.1, q0.9, `conf_lo` e `conf_hi` reportadas.
2. **Placebos mês a mês.** As `mos_*` dependem do mês M, então os dois placebos aplicam `placebo_days` ao quadro de cada mês; os doadores dependem só dos dias de emissão do quadro, a mesma permutação em todos os meses (a leitura 2 da H90).
3. **Métricas contra o ONS.** `standard_metrics.score` exige todos os métodos finitos na linha: entram as horas pontuadas com o `val_programado` (série NE de `standard_metrics.ne_ons`, mapeamento congelado da H61); a capacidade é `standard_metrics.siga_capacity` da data-alvo; horas sem dado de corte entram só em "todas". Os IC das diferenças vêm de `standard_metrics.level_ci` (bloco de 7 dias, 1000 sorteios, semente 0), só com ≥ 30 dias.
4. **Tercis do plano.** `plan_sin_dia` nas horas pontuadas, tercis sobre as horas com plano; horas sem plano num grupo à parte.
5. **Importância.** O ajuste de EGV do último mês refeito com as colunas daquele mês (`month_columns` e `fit_month_model`).

## Conferências do resultado (2026-10-24, depois do número)

Não mudam o método nem o portão.

1. **Determinismo contra uma execução anterior.** Uma segunda execução de `--stage describe` (14:19–14:34 BRT; load médio de 5 min entre 5,4 e 18,8, com outras sessões rodando estudos pesados junto) gravou os 14 arquivos de `data/processed/ne_ens_mos_plan/` (seis braços, seis grades densas, `cols.parquet`, `gate.json`) e a seção "Resultado" **byte a byte iguais** aos da primeira (14:07–14:18).
2. **As fontes reaproveitadas, conferidas no dado real.** EG e EV reproduzem os braços gravados pela H90a e pela H82a com diferença zero também em q0.1, q0.9, `conf_lo` e `conf_hi` (17 622 linhas cada); o envenenamento no dado real da curva foi feito na H90 ("Conferências do resultado", item 1) e o do plano é o da H81a.
3. **Leitura.** O ganho de EGV sobre EG vem das horas de corte planejado alto (tercil alto de `plan_sin_dia` +4,29 % [+2,20; +6,17]; baixo +0,68 % [−1,16; +2,26]) e, nas métricas padrão, das horas com corte (NMAE −0,21 pp contra EG; sem corte +0,03 pp). Mesmo assim, contra o `val_programado` do ONS a distância segue em +1,23 pp com corte e +0,65 pp sem corte; o ONS publica ~7 h depois da emissão.
4. **Revisão independente (fable-advisor, 2026-10-24) e o risco que decide.** Sem vazamento no código da H96: o plano de D (publicado ~17–21 h de D−1), as `mos_*` do mês, os placebos (conservadores: doadores do mesmo mês, inclusive posteriores), a junção e as métricas contra o ONS passaram. O risco que decide é a **safra do plano**, herdado da H81: as 4 colunas vêm do consolidado, e cerca de 5 % dos arquivos do plano foram regravados pelo ONS depois de começado o dia-alvo (`plan_cut_state.md`, "Ressalva"); a paridade consolidado × cópia ao vivo (`data/ons_forecast/`, desde 2026-10-18) ainda não foi medida (nenhum `data/processed/plan_cut_state/parity*`). O ganho de EGV sobre EG vem todo dessas 4 colunas; se a paridade mostrar diferença material em `plan_sin_dia`, esse ganho não é o que a emissão ao vivo veria, e só a sombra prospectiva decide. Ajustes pedidos pela revisão, nos testes: o controle vermelho do plano de D+1 passou a exigir que os quantis mudem, e o teste do portão vira também os itens 5 e 6.
