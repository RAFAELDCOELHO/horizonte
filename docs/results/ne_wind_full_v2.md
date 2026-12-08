# Eólica do NE: o corte realizado e o plano do ONS juntos sobre os índices da H50, com placebo próprio do plano (H111)

## Pré-registro

Escrito em 2026-10-24 **antes** de qualquer código de estudo e de qualquer número **novo** desta hipótese. Antes do congelamento só se fez leitura de código e de documentos (`docs/results/ne_points_cut.md` e `scripts/experiments/ne_points_cut.py`, H108, com o resultado; `tests/experiments/test_ne_points_cut.py`; `docs/results/ne_wind_points_plan.md` e `scripts/experiments/ne_wind_points_plan.py`, H100; `docs/results/plan_cut_state.md` e `scripts/experiments/plan_cut_state.py`, H81; `scripts/experiments/ne_points_reg.py`, `ne_wind_union.py`, `algo_gate.py`; o ledger). Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo, com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** com a linha do ledger (item 7), antes do código. Regra do sha256 do texto: da linha `## Pré-registro` até a linha anterior à primeira linha que começa por `## Resultado` ou por `## Desvio do pré-registro` (ou o fim do arquivo), sem as quebras de linha finais (`algo_gate.prereg_sha`).

O estudo tem uma só parte, **H111a**, retrospectiva e de desenvolvimento, que decide só se a variante vira **candidata a sombra**. Este estudo não declara nada.

### Origem: o registro nasce de dado já visto (declarado)

- **H108** (`ne_points_cut.md`, resultado no commit `c6634e4`): o braço **ACV** (a receita A da H50 + as 2 colunas do corte realizado + as 4 colunas do plano do ONS de D) foi o melhor braço do estudo (CRPS completo 937,0 MW) e, pela regra fixada antes dos números, **"V acrescenta"** ao corte realizado: ACV contra AC +2,44 % [+1,61; +3,35] (2025 +3,16 %, 2026 +1,37 % [−0,28; +3,34]), ACV contra AV +2,45 % [+1,32; +3,68], AC contra AV +0,01 % [−1,30; +1,27]. Lá o ACV era **descritivo e derivado**; a H108 escreveu que como primário seria outro registro. **Este é esse registro.**
- **Consequência, declarada antes:** os itens 1 (ACV contra AC) e o ganho de ACV contra A **já foram vistos**, no mesmo período, com as mesmas colunas e o mesmo treino; o único item cujo número ainda não existe é o **placebo do plano** (ACVp, ACVp3). O portão G111 é **necessário, nunca suficiente**, e **só o prospectivo decide**.
- **H100** (`ne_wind_points_plan.md`): AV contra o placebo **dentro do mês** AVp deu +1,27 % [−0,10; +2,61]; aquele placebo embaralhava dias do mesmo mês-calendário, inclusive dias **depois** de D, e preservava o nível mensal do plano. Os placebos daqui seguem o desenho da H108 (AC1, AC3): só leem planos de dias **estritamente passados**, a ≥ 30 dias de D.
- **H81** (`plan_cut_state.md`): o plano do ONS de D passou sozinho na produção do NE (V contra P +2,57 % [+1,38; +3,76]); a sombra `plan_cut_state` **não** foi declarada (`config/shadow.toml`).

### Hipótese

Na eólica do NE, as 4 colunas do plano de corte do ONS de D (publicado por volta das 17 a 21 h de D−1, antes da emissão das 13:00 de D) somadas à receita A da H50 **e** às 2 colunas do corte realizado da H108 reduzem o CRPS completo da D+1 contra a mesma receita sem o plano (AC), e o ganho vem **do plano do próprio dia**, não do nível do plano de um mês ou de um trimestre antes.

### Série

`ne_eol`, alvo D+1 00 a 23 h, emissão em D 13:00 BRT, tudo em UTC−3. Célula única: **m = 1**, IC de 95 %. O portão exige os quatro ICs ao mesmo tempo (itens 1 a 4), um teste de **interseção-união**: rejeita só se cada um rejeitar, e por isso não leva correção de multiplicidade.

### Dados

- **Quadros:** o de produção e o dos pontos da H50 (`ne_wind_points_plan.real_world`, que liga `NEML_NWP_OFFLINE=1`, `ne_solar_ens.offline` e `standard_metrics._forbid_network`: toda conexão é recusada).
- **Corte realizado:** os arquivos mensais `RESTRICAO_COFF_EOLICA_AAAA_MM.csv` do ONS em `data/raw/ons_curtailment/` do checkout principal, lidos por `ne_gefs_potential.load_cut`. Nenhum download.
- **Plano do ONS:** `PROGRAMACAO_X_PREVISAO` do dia de programação D, o consolidado de `plan_cut_state.HIST_DIR` (`data/raw/ons_programacao/xprev/`, desde 2024-10-01), lido por `plan_cut_state.read_plan` (o arquivo lido para D tem `dat_programacao` = D no conteúdo, senão o dia é NaN).
- **ONS `prog`** (só as métricas padrão): `standard_metrics.ne_ons("eol")`, que lê `data/processed/ons_compare_ne/` (`mapping.csv`, `coverage.json`) do checkout principal.

### As colunas

- **Corte (C):** `cut_frac_last` e `cut_frac_30d` de `ne_gefs_potential.cut_columns` com defasagem de publicação 1 (o dia D−1 e o rastro D−30..D−1), como o AC da H108, sem mudança.
- **Plano (V):** `plan_ret_h`, `plan_sin_h`, `plan_sin_dia`, `plan_ser_dia` de `plan_cut_state.plan_columns` (o plano de D para as horas-alvo de D+1), juntadas por `ne_wind_points_plan.plan_frame`, como o AV da H100 e o ACV da H108, sem mudança.

**Dia doador do placebo do plano** (o mesmo da H108, `ne_points_cut.donor_1` e `donor_3`, `DateOffset` do pandas, que corta no último dia do mês quando o dia não existe):

- **ACVp:** D' = D − 1 mês (o mesmo dia do mês anterior); se D − D' < 30 dias, D' = D − 2 meses. Ex.: 2025-03-15 → 2025-01-15; 2025-03-31 → 2025-02-28; 2025-05-31 → 2025-04-30.
- **ACVp3:** D' = D − 3 meses. Ex.: 2025-05-31 → 2025-02-28.

O placebo de D recebe as 4 colunas do plano **calculadas para o dia de emissão D'** (as que ACV tem em D', com a capacidade de D'), no treino e na previsão; **as 2 colunas do corte continuam as de D** (só o plano é trocado). O plano mais novo lido por um placebo em D é o de D' ≤ D − 30 dias, publicado em D' − 1. Isso é conferido por uma guarda que recusa (`LeakageError`) um doador a menos de 30 dias de D.

### Braços

- **P** = produção (alinhamento, igualdade e descritivas); reproduz o cache de produção bit a bit, senão o estudo para.
- **A** = a receita da H50; reproduz `operational_d1_preds_points_A.parquet` bit a bit, senão o estudo para.
- **AC** (controle) = A + C, o AC da H108 (`ne_points_cut.frames`).
- **ACV** (primário) = A + C + V, o ACV da H108.
- **ACVp** (placebo 1) = A + C + V do doador ACVp.
- **ACVp3** (placebo 2) = A + C + V do doador ACVp3.

Todos com o treino, o calibrador e o recorte de produção (`operational_d1.walk_forward`, refit mensal desde `NWP_TRAIN_START`, `ne_ifs_ens.deliver`), parâmetros de produção.

**Reprodução da H108.** Os braços gravados da H108 não existem mais (o diretório de saída ficava num worktree já removido). "AC e ACV iguais aos da H108" é lido assim: os quadros vêm das funções da H108 sem mudança, e a tabela de braços da H108 se reproduz **no dígito impresso**, nas mesmas horas pontuadas: 15 414 horas em 646 dias; AC CRPS 960,5 MW, RMSE do q50 1812,9 MW, cobertura 0,799, largura 4285 MW, P(y ≤ q50) 0,587, PIT 0,0271; ACV 937,0, 1748,2, 0,799, 4184, 0,580, 0,0253. Os braços deste estudo ficam gravados em `data/processed/ne_wind_full_v2/` para comparações bit a bit futuras.

### H111a: retrospectiva (desenvolvimento, sem veredito)

#### Janela, linhas e métricas

Dias de emissão **2025-01-01..2026-10-12**; linhas pontuadas: as que todos os braços entregam com realizado, q50, intervalo e grade densa finitos (`ne_wind_union.align`).

- **Primária:** ganho relativo do **CRPS completo** de ACV contra AC, `1 − CRPS_ACV / CRPS_AC`, IC 95 % de bloco móvel de 7 dias (`algo_gate.block_skill_ci`, 1000 sorteios, semente 0).
- **Secundárias:** ACV contra ACVp, contra ACVp3 e contra A; RMSE do q50 de ACV contra AC; por ano; cobertura do intervalo entregue de 80 %; P(y ≤ q50); desvio máximo do PIT de 10 classes.
- **Descritivas (não decidem):** AC contra A; ACVp e ACVp3 contra AC (quanto o plano de outro dia soma ao corte); ACV e A contra P; o ganho de ACV contra AC por **tercil do corte planejado** (`plan_sin_dia` do plano de D, cortes nos tercis das linhas pontuadas com valor, mais o grupo "sem plano"), CRPS e RMSE com IC; a importância das 4 colunas do plano no último ajuste de ACV; NMAE e NRMSE do q50 de P, A, AC e ACV e do `val_programado` do ONS em % da capacidade SIGA da data-alvo, em todas as horas, **com corte** e **sem corte**, com IC 95 % das diferenças ACV − AC, ACV − ONS, AC − ONS e ACV − A, pelas funções de `standard_metrics.py` (o `val_programado` sai ~7 h depois da emissão; o estado de corte é o realizado do dia-alvo, estratificação depois do fato).

#### Portão G111 (vira candidata a sombra?)

Calculado por `scripts/experiments/ne_wind_full_v2.py --stage describe`, a criar depois do commit deste registro. Vale se, ao mesmo tempo:

1. **Contra o controle:** ganho de CRPS completo de ACV contra AC com limite inferior do IC 95 % > 0 (já visto na H108; necessário, não informativo);
2. **Placebo do mês anterior:** ganho de CRPS completo de ACV contra ACVp com limite inferior do IC 95 % > 0;
3. **Placebo do trimestre anterior:** ganho de CRPS completo de ACV contra ACVp3 com limite inferior do IC 95 % > 0;
4. **Contra a base:** ganho de CRPS completo de ACV contra A com limite inferior do IC 95 % > 0 (já visto na H108);
5. **2026 (item 6 da política):** estimativa pontual do ganho de CRPS de ACV contra AC em 2026-01-01..2026-10-12 ≥ 0 (o IC é reportado);
6. **RMSE do q50:** ganho pontual de ACV contra AC ≥ 0;
7. **Cobertura:** cobertura do intervalo entregue de 80 % de ACV em **0,80 ± 0,02**;
8. **PIT:** desvio máximo do PIT de ACV ≤ o de AC + 0,01;
9. **Igualdade:** P e A reproduzem as gravações bit a bit; AC e ACV reproduzem a tabela da H108 no dígito impresso, nas mesmas 15 414 horas.

Se G111 vale, ACV é **candidata a sombra** `ne_wind_full_v2` (rótulo máximo; declarar é decisão do Tier 1, junto da `plan_cut_state` (H81) e da `ne_points_cut` (H108), depois da paridade do plano e da pontualidade do corte, abaixo). Se não vale, fica **descritiva**. Se o item 9 falhar, o estudo para antes de qualquer outro número.

#### Ressalvas declaradas antes

- **Safra do plano:** o treino e o portão leem o consolidado; a emissão leria a cópia ao vivo (`data/ons_forecast/`, desde 2026-10-18). Na pesquisa de 2026-10-22 (H81) cerca de 5 % dos arquivos do plano dos últimos 60 dias foram regravados depois de começado o dia-alvo. A paridade consolidado × cópia ao vivo **não foi medida**; a H81 a prevê com ≥ 30 dias de sobreposição, por volta de 2026-11-17.
- **Safra do corte realizado:** o ONS reprocessou todo 2024-04..2026-05 do conjunto de restrição em 2026-10-05 (`ons_curtailment`, cabeçalho). O estudo vê a versão consolidada; uma emissão ao vivo veria a primeira publicação de D−1. Não medido aqui.
- **Pontualidade do arquivo mensal do corte:** a defasagem 1 supõe D−1 completo às 13:00 de D, medido num dia só (12:07 BRT em 2026-10-13). O registrador (`scripts/archive_ons_detail.py`, `data/ons_detail/punctuality/<D-1>.json`) grava a partir de 2026-10-25; nenhum dia medido na data deste registro. A H108 mediu o custo da defasagem 2 no AC (2026: −2,42 % [−3,95; −0,90]); este estudo não roda ACV com defasagem 2.
- **Histórico curto do plano nos placebos:** o consolidado começa em 2024-10-01. No treino do primeiro mês pontuado (2025-01) ACV tem 3 meses de plano, ACVp 2 e ACVp3 nenhum (todas as colunas do plano NaN, o LightGBM não as usa). Em 2025 isso **favorece ACV** contra os placebos por um motivo que não é o plano do dia; 2026 (≥ 12 meses de plano em todos os braços) é o recorte limpo, reportado por ano.
- **Placebos e sazonalidade:** ACVp e ACVp3 também mudam a estação do plano; um ganho de ACV contra eles mistura o valor do plano do dia com o do nível sazonal. Aceito: o portão pergunta se o plano do dia vale mais que um plano passado, não isola a estação.

### Vazamento: testes exigidos antes de qualquer número

Todos vistos primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_ne_wind_full_v2.py`:

1. **Doador do plano.** As 4 colunas de ACVp e ACVp3 em D são as do plano de D' = `donor_1(D)` / `donor_3(D)` (as de ACV em D'); as 2 colunas do corte continuam as de D; um doador a menos de 30 dias de D é recusado.
2. **O placebo do plano é do passado.** Envenenar os planos a partir de D − 29 dias não muda as colunas do plano de ACVp e ACVp3 em D.
3. **Envenenamento do futuro no walk-forward, tolerância zero.** Corromper o realizado, o NWP e os índices a partir de D, o corte realizado a partir de D (o D−1 é o mais novo publicado às 13:00) e os planos a partir de D+1 (o plano de D+1 sai por volta das 19 h de D, depois da emissão) deixa os quantis de ACV e de ACVp (brutos, intervalo e grade densa) de todos os dias de emissão até D idênticos. Controles vermelhos: corromper o plano de D muda ACV; corromper o corte a partir de D−1 muda ACV.
4. **A produção fica intacta:** P é `operational_d1.walk_forward` bit a bit, A é o walk-forward da H50 bit a bit, os quadros de AC e de ACV são os de `ne_points_cut.frames` bit a bit, e rodar o estudo não altera os quadros de entrada.
5. **Rede.** `describe` passa por `ne_wind_points_plan.real_world` (que recusa toda conexão) antes de ler qualquer dado.

### Família de Holm da promoção (política do ledger, item 6)

A incumbente equivalente é a sombra **`ne_points`** (A). ACV só entraria na família de promoção se G111 valesse **e** vencesse A em 2026-01-01..2026-10-12 com IC 95 % > 0 em CRPS completo **e** em RMSE do q50. Nesse caso a família do placar passaria de **m = 12** (na data deste registro, `shadow_scoreboard.md`, commit `734a456`) para m = 13, com Holm sobre a família inteira na data da leitura (DM-HLN, `evaluation.significance.dm_test_by_day`). Se a `ne_points_cut` (AC) ou a `plan_cut_state` também forem declaradas, cada uma é uma célula a mais. Relatado, não declarado.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12, inclusive o G111 (cujos itens 1 e 4 já foram vistos); os descritivos; qualquer variante derivada depois de ver o resultado (outras colunas do plano ou do corte, outro doador, a defasagem 2, o plano ao vivo, as usinas, a solar): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda `src/`, `config/`, `scripts/shadow*.py`, `train_shadow.py`, workflows, a emissão ou o site. Não declara sombra. Não acessa a rede. Não reajusta nada depois de ver resultado.

### Como rodar (a criar depois do commit deste registro)

```
NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 python scripts/experiments/ne_wind_full_v2.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/ne_wind_full_v2.py --stage describe` em 2026-10-25. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a variante vira candidata a sombra (portão G111), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os itens 1 e 4 (ACV contra AC e contra A) já tinham sido vistos na H108. Os testes do pré-registro (`tests/experiments/test_ne_wind_full_v2.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número. Caches de NWP lidos como estão e toda conexão recusada.

Insumos: o quadro de produção e o dos pontos da H50 (22631 linhas), o realizado até 2026-10-12 23:00:00-03:00, o corte do ONS de 2021-10-01 00:00:00-03:00 a 2026-10-12 23:00:00-03:00, 746 arquivos do plano do ONS, a capacidade SIGA e o calibrador de produção. Load médio de 1 / 5 / 15 min no início e no fim: [2.99, 4.26, 4.05] / [5.06, 5.15, 4.52].

### Verificações

- **Igualdade:** P contra o cache de produção 17622 linhas, |Δ| máx. 0.00e+00; A contra `operational_d1_preds_points_A.parquet` 17622 linhas, |Δ| máx. 0.00e+00 → reproduzem.
- **AC e ACV contra a tabela da H108** (meu valor (H108), no dígito impresso; horas pontuadas iguais: vale): AC crps 960.5 (960.5), rmse 1812.9 (1812.9), coverage 0.799 (0.799), width 4285.0 (4285), below 0.587 (0.587), pit_dev 0.0271 (0.0271); ACV crps 937.0 (937.0), rmse 1748.2 (1748.2), coverage 0.799 (0.799), width 4184.0 (4184), below 0.58 (0.58), pit_dev 0.0253 (0.0253) → reproduzem.
- Horas pontuadas: 15414 em 646 dias (2025-01-01..2026-10-11), as mesmas em todos os braços.

### Braços

| braço | CRPS (MW) | RMSE q50 (MW) | cobertura 80 % | largura (MW) | P(y ≤ q50) | PIT |
|---|---|---|---|---|---|---|
| P | 1121.7 | 2106.9 | 0.803 | 5032 | 0.614 | 0.0380 |
| A | 994.4 | 1918.0 | 0.799 | 4376 | 0.623 | 0.0408 |
| AC | 960.5 | 1812.9 | 0.799 | 4285 | 0.587 | 0.0271 |
| ACV | 937.0 | 1748.2 | 0.799 | 4184 | 0.580 | 0.0253 |
| ACVp | 960.4 | 1809.0 | 0.799 | 4292 | 0.590 | 0.0286 |
| ACVp3 | 958.5 | 1800.1 | 0.798 | 4313 | 0.581 | 0.0250 |

| comparação | CRPS (IC 95 %) | RMSE q50 | CRPS 2025 | CRPS 2026 |
|---|---|---|---|---|
| ACV vs AC | +2.44 % [+1.61; +3.35] | +3.57 % [+2.52; +4.69] | +3.16 % [+2.33; +4.03] | +1.37 % [-0.28; +3.34] |
| ACV vs ACVp | +2.44 % [+1.48; +3.43] | +3.36 % [+2.25; +4.57] | +3.31 % [+2.12; +4.59] | +1.13 % [-0.30; +2.73] |
| ACV vs ACVp3 | +2.25 % [+1.32; +3.23] | +2.88 % [+1.91; +4.10] | +2.66 % [+1.52; +3.84] | +1.64 % [+0.24; +3.31] |
| ACV vs A | +5.77 % [+4.32; +7.32] | +8.85 % [+7.09; +10.73] | +5.38 % [+3.66; +6.96] | +6.33 % [+3.62; +8.97] |
| AC vs A | +3.41 % [+2.16; +4.74] | +5.48 % [+3.97; +6.98] | +2.29 % [+0.65; +3.82] | +5.03 % [+3.11; +6.81] |
| ACVp vs AC | +0.00 % [-0.80; +0.73] | +0.22 % [-0.58; +0.99] | -0.15 % [-1.08; +0.70] | +0.24 % [-1.02; +1.40] |
| ACVp3 vs AC | +0.20 % [-0.54; +0.92] | +0.71 % [-0.17; +1.54] | +0.52 % [-0.35; +1.38] | -0.27 % [-1.47; +0.93] |
| A vs P | +11.35 % [+6.12; +15.47] | +8.97 % [+3.04; +13.93] | +10.56 % [+2.75; +16.77] | +12.47 % [+7.18; +17.42] |
| ACV vs P | +16.47 % [+11.90; +20.15] | +17.02 % [+12.00; +21.23] | +15.37 % [+8.82; +20.79] | +18.01 % [+12.99; +22.64] |

### Portão G111

1 ACV contra AC com IC 95 % > 0 vale; 2 ACV contra ACVp com IC 95 % > 0 vale; 3 ACV contra ACVp3 com IC 95 % > 0 vale; 4 ACV contra A com IC 95 % > 0 vale; 5 2026 contra AC pontual ≥ 0 vale; 6 RMSE do q50 contra AC ≥ 0 vale; 7 cobertura 0,80 ± 0,02 vale; 8 PIT ≤ AC + 0,01 vale; 9 igualdade (P e A bit a bit; AC e ACV = H108) vale.

**Resultado de G111:** **vale**: ACV é **candidata a sombra** `ne_wind_full_v2` (declarar é decisão do Tier 1, junto da `plan_cut_state` e da `ne_points_cut`, depois da paridade do plano e da pontualidade do corte).

<!-- G111 {"family": true, "holds": true, "items": {"1_control": true, "2_month": true, "3_quarter": true, "4_base": true, "5_2026": true, "6_rmse": true, "7_coverage": true, "8_pit": true, "9_equality": true}} -->

### Checagem do item 6 da política (contra a `ne_points`, A)

Recorte 2026-01-01..2026-10-12 (281 dias): ACV contra A CRPS +6.33 % [+3.62; +8.97], RMSE +9.78 % [+5.85; +13.63]; ACV contra AC CRPS +1.37 % [-0.28; +3.34], RMSE +2.40 % [+0.28; +4.67] → entraria na família (m = 12 → 13).

### Ganho por tercil do corte planejado (descritivo)

Cortes nos tercis de `plan_sin_dia`: 0.0455 e 0.1483.

| tercil | dias | CRPS ACV vs AC | RMSE ACV vs AC |
|---|---|---|---|
| baixo | 216 | +0.91 % [-0.91; +2.52] | +0.59 % [-1.24; +2.41] |
| médio | 214 | +2.45 % [+0.98; +3.75] | +2.91 % [+1.36; +4.26] |
| alto | 214 | +3.82 % [+2.31; +5.63] | +6.11 % [+4.55; +8.38] |
| sem plano | 2 | +4.24 % [-1.28; +8.36] | +1.45 % [-12.42; +8.73] |

### Métricas padrão contra o ONS (descritivas, `standard_metrics.py`)

NMAE do q50 em % da capacidade SIGA da data-alvo; corte = corte do NE > 1 % da capacidade (o realizado do dia-alvo, estratificação depois do fato); diferenças em pontos percentuais com IC 95 % de bloco de 7 dias (negativo = o primeiro erra menos). O `val_programado` sai ~7 h depois da emissão das 13:00.

| horas | n horas (dias) | NMAE P | NMAE A | NMAE AC | NMAE ACV | NMAE ONS prog | ACV − AC | ACV − ONS | AC − ONS | ACV − A |
|---|---|---|---|---|---|---|---|---|---|---|
| todas | 15366 (644) | 5.08 % | 4.57 % | 4.35 % | 4.20 % | 3.61 % | -0.14 pp [-0.19; -0.10] | +0.59 pp [+0.34; +0.87] | +0.74 pp [+0.47; +1.04] | -0.37 pp [-0.47; -0.28] |
| com corte | 10440 (602) | 4.82 % | 4.71 % | 4.45 % | 4.22 % | 3.24 % | -0.22 pp [-0.28; -0.17] | +0.99 pp [+0.68; +1.34] | +1.21 pp [+0.88; +1.59] | -0.48 pp [-0.60; -0.38] |
| sem corte | 4926 (461) | 5.64 % | 4.30 % | 4.13 % | 4.16 % | 4.40 % | +0.03 pp [-0.02; +0.07] | -0.24 pp [-0.48; +0.01] | -0.27 pp [-0.52; -0.00] | -0.14 pp [-0.25; -0.04] |

### Descritivas (não decidem)

Importância no último ajuste de ACV (mês 2026-10-01, 75 colunas): `plan_ret_h` 0.9 % (posição 28), `plan_sin_h` 1.2 % (posição 19), `plan_sin_dia` 1.0 % (posição 25), `plan_ser_dia` 1.2 % (posição 20), `cut_frac_last` 1.6 % (posição 15), `cut_frac_30d` 2.2 % (posição 10); as oito maiores: `same_hour_d1` 21.9 %, `nwp_ifs_wind_speed_100m_idx_s` 10.0 %, `nwp_ifs_wind_speed_100m_idx_n` 5.4 %, `nwp_wind_speed_100m_idx_s` 4.0 %, `nwp_icon_wind_speed_100m_idx_n` 3.7 %, `same_hour_d7` 3.4 %, `dow` 3.4 %, `doy_sin` 2.6 %.

### Leitura e ressalvas (escritas depois dos números; não decidem)

- **2ª execução** byte a byte igual à 1ª (os 6 `arm_*.parquet` e `dense_*.npy`, o documento e `gate.json`, salvo o load médio). AC e ACV reproduzem a tabela da H108 no dígito impresso, nas mesmas 15 414 horas.
- **O plano de outro dia não soma nada ao corte.** ACVp contra AC +0,00 % [−0,80; +0,73] e ACVp3 contra AC +0,20 % [−0,54; +0,92]: diferente do corte realizado (na H108, cerca de 40 % do ganho de AC era o nível do regime), o ganho do plano não aparece com o plano de um mês ou de um trimestre antes. O que ACV ganha de AC (+2,44 %) é o plano do próprio dia.
- **2026 é mais fraco.** ACV contra AC em 2026 +1,37 % [−0,28; +3,34] e contra ACVp +1,13 % [−0,30; +2,73]: os ICs incluem 0; só contra ACVp3 o IC de 2026 fica acima de 0 (+1,64 % [+0,24; +3,31]). O período inteiro passa por causa de 2025 (+3,16 % contra AC). A ressalva do histórico curto do plano em 2025 (registro) atinge os placebos, mas em 2025 ACVp ficou igual a AC (−0,15 % [−1,08; +0,70]), então o desconto não fabrica o ganho de ACV contra AC; ele continua a ser o número de 2025 que mais pesa. O item 5 do portão (2026 pontual ≥ 0) vale, mas o ganho em 2026 tem cerca de metade do tamanho.
- **O ganho cresce com o corte planejado:** tercil baixo de `plan_sin_dia` +0,91 % [−0,91; +2,52], médio +2,45 % [+0,98; +3,75], alto +3,82 % [+2,31; +5,63]; é o mecanismo do registro (o rateio do ENE no SIN), estratificado pelo plano de D, que é conhecido na emissão.
- **Contra o ONS:** NMAE de ACV 4,20 % contra 3,61 % do `val_programado` (+0,59 pp [+0,34; +0,87]; o ONS publica ~7 h depois da emissão, com mais informação); com corte +0,99 pp; sem corte −0,24 pp [−0,48; +0,01] (o IC encosta em 0).
- **Item 6 da política:** contra A em 2026 +6,33 % [+3,62; +8,97], RMSE +9,78 % [+5,85; +13,63] → entraria na família (m = 12 → 13) **se** declarada; contra AC (a candidata não declarada da H108) o IC de 2026 inclui 0.
- **Não medido, como declarado:** a paridade consolidado × cópia ao vivo do plano (~2026-11-17), a safra do corte e a pontualidade do arquivo mensal (0 dias registrados na data deste resultado; o registrador começa em 2026-10-25).
- **Revisão independente:** não feita nesta frente (o `fable-advisor` cabe ao Tier 1).

## Desvio do pré-registro

Escrito em 2026-10-25, **antes** de qualquer número novo desta hipótese (nenhum braço rodou com dado real). A seção "## Pré-registro" não muda (sha256 `fac3e9809c70…aca13c`, commit `e6db6e8`). São leituras que o texto deixou ao código; nenhuma muda o método, os braços, as métricas ou o portão.

1. **Controle vermelho do corte (teste 3).** No mundo sintético o corte é ruído e o LightGBM leve dos testes não divide nele: corromper o corte a partir de D−1 muda as colunas `cut_frac_last` e `cut_frac_30d` de ACV em D, mas não os quantis. O teste confere a mudança **nas colunas** do quadro de ACV em D (o que o walk-forward recebe; o teste 4 mostra que os quantis são `walk_forward` desse quadro bit a bit). O teste de envenenamento sem mudança (teste 3) passou a conferir, além dos quantis, as 6 colunas novas de ACV, ACVp e ACVp3 em todos os dias de emissão até D, com o modelo usando-as ou não.
2. **P e A uma vez só.** `describe` roda P e A por `ne_points_reg.run` para a igualdade e reaproveita esses walk-forwards nos braços (a H108 os rodava duas vezes); o teste 4 confere que o resultado é o mesmo.
3. **Grupo "sem plano" dos tercis:** reportado só com ≥ 2 linhas pontuadas sem `plan_sin_dia` (o IC de bloco não existe com menos).
4. **Testes acrescentados** além dos exigidos: as features dos braços são as da H108; a regra do item 9 lê a tabela da H108 no dígito impresso e exige as mesmas horas pontuadas; os tercis caem nos grupos certos em linhas calculadas à mão.
5. **Mutantes** (cada um deixa `tests/experiments/test_ne_wind_full_v2.py` vermelho; o código foi restaurado depois, 16 testes verdes): M1 sem a guarda dos 30 dias no doador do plano (1 falha); M2 ACVp3 a um mês (1); M3 o placebo com o plano do próprio D (4 falhas e 5 erros); M4 o placebo com o plano de D − 29 dias e a guarda a 29 (4); M5 as colunas do corte do placebo com defasagem 2 (2); M6 com defasagem 0, o corte do próprio D (3 falhas e 5 erros); M7 toda leitura do plano é a do plano de D+1 (3); M8 item 2 do portão contra AC (1); M9 a reprodução da H108 sem conferir as horas pontuadas (1); M10 os placebos sem as features do plano (1); M11 os tercis contra A (1).

## Decisões em aberto para o autor (não decididas)

Acrescentado em 2026-10-25, depois do resultado; não muda o pré-registro (sha256 `fac3e9809c70…aca13c`).

1. **Que sombra declarar.** `ne_wind_full_v2` (ACV, H111), `ne_points_cut` (AC, H108) e `plan_cut_state` (V sobre a produção, H81) são candidatas que se sobrepõem; cada uma declarada com família é uma célula a mais no Holm (m = 12 hoje). Declarar só ACV no lugar das outras duas no NE eólico custa uma célula; declarar as três custa três e mede quase a mesma coisa.
2. **Quando.** As duas ressalvas não medidas valem para ACV ao mesmo tempo: a paridade do plano (≥ 30 dias de cópia ao vivo, ~2026-11-17) e a pontualidade do arquivo mensal do corte (a H108 sugeriu 10 a 14 dias de registro antes de declarar).
3. **Comportamento num dia sem insumo**, a fixar na declaração antes do primeiro dia: sem a cópia ao vivo do plano de D, ou sem D−1 completo no arquivo do corte às 13:00, a sombra não emite (fail-closed), emite com o insumo defasado (o custo da defasagem 2 do corte em 2026 foi −2,42 % no AC da H108; ACV com defasagem 2 não foi medido), ou emite com as colunas vazias (não medido).

## Revisão independente (2026-10-25)

Revisão só de leitura pelo `fable-advisor` (modelo Fable 5), pedida pelo orquestrador antes de qualquer declaração, sobre `docs/results/ne_points_cut.md` + `scripts/experiments/ne_points_cut.py` (H108) e `docs/results/ne_wind_full_v2.md` + `scripts/experiments/ne_wind_full_v2.py` (H111), com os testes. Não rodou código.

- **Veredito:** H108 sólida com ressalvas; H111 sólida com ressalvas, mais fortes. Sem vazamento temporal no código; placebos fazem o que dizem (`past_columns` e `past_plan` recusam doador a menos de 30 dias; o plano de D vem de `dat_programacao` = D, nunca D+1); P e A bit a bit nas mesmas 15 414 horas.
- **Alta (bloqueia a declaração, não o estudo):** a safra do corte não era observável. O registrador de pontualidade fazia só HEAD + 4 kB do CSV mensal não-detail que alimenta `cut_frac_*`. Correção feita: `scripts/archive_ons_detail.py::record_cut_vintage` grava write-once as linhas NE de D−1 da primeira safra (merge `6067ba8`); a comparação primeira safra × consolidado depois de 30 dias decide.
- **Média:** a safra do plano (cerca de 5 % dos arquivos regravados depois de começado o dia-alvo) tem direção que infla ACV contra AC; com o marginal de 2026 em +1,37 % [−0,28; +3,34], ACV não deve ser declarada antes da paridade do plano (~2026-11-17). Recomendação para a decisão em aberto: declarar AC (`ne_points_cut`) quando a pontualidade e a safra estiverem medidas; ACV, no máximo, fora da família até a paridade; não declarar as três (AC, ACV e `plan_cut_state`).
- **Média:** durabilidade dos braços (os da H108 se perderam com o worktree): os da H111 foram copiados para `data/processed/ne_wind_full_v2/` do checkout principal com `SHA256SUMS` (fora do git). Proveniência: o `gate.json` não grava o sha256 dos CSVs do corte nem dos xprev lidos (a fazer na próxima execução).
- **Baixa:** o controle vermelho da H108 não isola o corte de D−1 (coberto indiretamente pela H107 e pela H111); na H111 os itens 1 e 2 do portão são o mesmo teste, porque ACVp ≈ AC.
