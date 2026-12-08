# Eólica do NE: o regime do corte realizado sobre os índices da H50, com placebos estritamente passados (H108)

## Pré-registro

Escrito em 2026-10-24 **antes** de qualquer código de estudo e de qualquer número **novo** desta hipótese. Antes do congelamento só se fez leitura de código e de documentos (`scripts/experiments/ne_gefs_potential.py` e `docs/results/ne_gefs_potential.md`, H107, com o resultado; `scripts/experiments/ne_wind_points_plan.py` e `docs/results/ne_wind_points_plan.md`, H100, com o resultado; `docs/results/plan_cut_state.md`, H81; `scripts/experiments/sol_twostage.py`, `plants_obs_wind.py`, `ne_ensemble_control.py`; `scripts/operational_d1.py`; `config/shadow.toml`). Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo, com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** com a linha do ledger (item 7), antes do código. Regra do sha256 do texto: da linha `## Pré-registro` até a linha anterior à primeira linha que começa por `## Resultado` ou por `## Desvio do pré-registro` (ou o fim do arquivo), sem as quebras de linha finais (`algo_gate.prereg_sha`).

O estudo tem uma só parte, **H108a**, retrospectiva e de desenvolvimento, que decide só se a variante vira **candidata a sombra**. Este estudo não declara nada.

### Origem da hipótese, e o que ela já viu (declarado: o braço primário já foi medido)

- **H107** (`ne_gefs_potential.md`, commit `6f7a2f4`): o braço de **controle** AC (a receita A da H50 + `cut_frac_last` + `cut_frac_30d`, defasagem 1) deu, **nesta mesma janela e com estas mesmas colunas**, AC contra A CRPS completo +3,41 % [+2,16; +4,74], RMSE +5,48 %, 2025 +2,29 %, 2026 +5,03 %, NMAE −0,23 pp. O item 1 do portão abaixo (AC contra A) **já é conhecido** e não é evidência nova: este registro existe para os itens 2 e 3.
- **O que o H107 não separou:** AC não teve placebo. O placebo da H107 (AGp, as 3 colunas novas embaralhadas entre dias do **mesmo mês-calendário**, inclusive dias **depois** de D) ainda ganhou de A (+1,49 % [+0,49; +2,46]): o embaralhamento dentro do mês preserva o nível mensal do corte e empresta dias futuros. No NE agregado, o estado do corte (`curtailment_d1.py`) já não tinha sido promovido porque o placebo reproduzia o ganho. Os dois placebos daqui (AC1, AC3) só usam colunas de dias de emissão **estritamente passados**, e o mais novo dia lido por eles fica a ≥ 30 dias de D.
- **H100** (`ne_wind_points_plan.md`): AV (A + as 4 colunas do plano de corte do ONS de D, `plan_cut_state.plan_columns`) contra A +3,40 % [+2,21; +4,48]; contra o placebo dentro do mês AVp +1,27 % [−0,10; +2,61] (célula V não valeu). **H81** (`plan_cut_state.md`): o plano do ONS de D passou sozinho na produção do NE; a sombra `plan_cut_state` ainda não foi declarada (`config/shadow.toml`). Os números de AV e de ACV abaixo são descritivos e não foram vistos com as colunas do corte realizado.
- **A base é a receita A da H50** (`ne_points`), a melhor da eólica do NE no desenvolvimento (H97, H101, H103).

Consequência, declarada antes: o período foi usado por muitos estudos da eólica do NE, e o braço primário já foi visto; o portão G108 é **necessário, nunca suficiente**.

### Hipótese

Na eólica do NE, as duas colunas do regime do corte realizado conhecidas às 13:00 de D (a fração cortada do potencial em D−1 e no rastro D−30..D−1) somadas à receita A reduzem o CRPS completo da D+1, e o ganho vem do **corte recente** (o que aconteceu nos 30 dias antes de D), não do nível do corte de um mês ou de um trimestre antes.

### Série

`ne_eol`, alvo D+1 00 a 23 h, emissão em D 13:00 BRT, tudo em UTC−3. Célula única: **m = 1**, IC de 95 % (o portão exige os três ICs ao mesmo tempo, um teste de interseção-união, sem correção).

### Dados

- **Corte:** os arquivos mensais `RESTRICAO_COFF_EOLICA_AAAA_MM.csv` do ONS em `data/raw/ons_curtailment/` do checkout principal (2021-10 a 2026-10; os de 2021-10 a 2024-01 baixados pela H107, manifesto `h107_fetch_manifest.json`), lidos por `ne_gefs_potential.load_cut` (`ons_curtailment.load_hourly`). Nenhum download.
- **Plano do ONS** (só AV e ACV): `plan_cut_state.plan_columns` sobre os arquivos de `plan_cut_state.HIST_DIR`, como na H100 (`ne_wind_points_plan.plan_frame`).
- **Quadros:** o de produção e o dos pontos da H50 (`ne_wind_points_plan.real_world`).
- **Sem rede:** `NEML_NWP_OFFLINE=1`, `ne_solar_ens.offline` e `standard_metrics._forbid_network` (chamados por `ne_wind_points_plan.real_world`).

### As colunas

`cut_frac_last` e `cut_frac_30d` de `ne_gefs_potential.cut_columns` (H107, sem mudança): a fração cortada do potencial no dia D − `lag` e a soma do corte sobre a soma do potencial nos 30 dias que terminam em D − `lag` (NaN se faltar algum dos 30), conferidas por `ons_curtailment.assert_curtailment_point_in_time` com o piso na defasagem de produção (`PUBLICATION_LAG_DAYS` = 1).

**Dia doador dos placebos** (para o dia de emissão D; `DateOffset` do pandas, que corta no último dia do mês quando o dia não existe):

- **AC1:** D' = D − 1 mês; se D − D' < 30 dias, D' = D − 2 meses. Ex.: 2025-03-15 → 2025-01-15; 2025-03-31 → 2025-02-28; 2025-05-31 → 2025-04-30.
- **AC3:** D' = D − 3 meses. Ex.: 2025-05-31 → 2025-02-28.

O placebo de D recebe as duas colunas **calculadas para o dia de emissão D'** (as mesmas de AC em D', com defasagem 1), no treino e na previsão. O dado mais novo lido por um placebo em D é, portanto, D' − 1 ≤ D − 31 dias, e o rastro de 30 dias do doador não se sobrepõe ao de AC em D. Isso é conferido por `assert_curtailment_point_in_time` contra D − 31 dias.

### Braços

- **P** = produção (alinhamento e descritivas); reproduz o cache de produção bit a bit, senão o estudo para.
- **A** = a receita da H50; reproduz `operational_d1_preds_points_A.parquet` bit a bit, senão o estudo para.
- **AC** (primário) = A + `cut_frac_last` + `cut_frac_30d` (defasagem 1), o AC da H107.
- **AC1** (placebo 1) = A + as duas colunas do doador de AC1.
- **AC3** (placebo 2) = A + as duas colunas do doador de AC3.
- **ACl2** (descritivo, sensibilidade da defasagem de publicação) = AC com defasagem 2.
- **AV** (descritivo) = A + as 4 colunas do plano de D, o AV da H100.
- **ACV** (descritivo) = A + as 2 colunas do corte + as 4 do plano.

Todos com o treino, o calibrador e o recorte de produção (`operational_d1.walk_forward`, refit mensal desde `NWP_TRAIN_START`, `ne_ifs_ens.deliver`), parâmetros de produção.

### H108a: retrospectiva (desenvolvimento, sem veredito)

#### Janela, linhas e métricas

Dias de emissão **2025-01-01..2026-10-12**; linhas pontuadas: as que todos os braços entregam com realizado, q50, intervalo e grade densa finitos (`ne_wind_union.align`).

- **Primária:** ganho relativo do **CRPS completo** de AC contra A, IC 95 % de bloco móvel de 7 dias (`algo_gate.block_skill_ci`, 1000 sorteios, semente 0).
- **Secundárias:** AC contra AC1 e contra AC3; RMSE do q50 de AC contra A; por ano; cobertura do intervalo entregue de 80 %; P(y ≤ q50); desvio máximo do PIT de 10 classes.
- **Descritivas (não decidem):** AC1 e AC3 contra A; ACl2 contra AC; AV contra A; ACV contra AC e contra AV; AC contra AV; todos contra P; a importância das 2 colunas no último ajuste de AC; NMAE e NRMSE do q50 de P, A, AC, AV e ACV e do `val_programado` do ONS em % da capacidade SIGA da data-alvo, em todas as horas e por estado de corte, com IC 95 % das diferenças AC − A, AC − ONS e ACV − AC, pelas funções de `standard_metrics.py` (o `val_programado` sai ~7 h depois da emissão; o estado de corte é o realizado do dia-alvo, estratificação depois do fato).

#### Portão G108 (vira candidata a sombra?)

Calculado por `scripts/experiments/ne_points_cut.py --stage describe`, a criar depois do commit deste registro. Vale se, ao mesmo tempo:

1. **CRPS completo contra A:** ganho de AC contra A com limite inferior do IC 95 % > 0 (já visto na H107; necessário, não informativo);
2. **Placebo do mês anterior:** ganho de CRPS completo de AC contra AC1 com limite inferior do IC 95 % > 0;
3. **Placebo do trimestre anterior:** ganho de CRPS completo de AC contra AC3 com limite inferior do IC 95 % > 0;
4. **2026:** estimativa pontual do ganho de CRPS de AC contra A em 2026-01-01..2026-10-12 ≥ 0 (o IC é reportado);
5. **RMSE do q50:** ganho pontual de AC contra A ≥ 0;
6. **Calibração:** cobertura do intervalo entregue de 80 % de AC em **0,80 ± 0,02** e desvio máximo do PIT de AC ≤ o de A + 0,01;
7. **Igualdade:** P e A reproduzem as gravações bit a bit.

Se G108 vale, a variante é **candidata a sombra** `ne_points_cut` (rótulo máximo; declarar é decisão do Tier 1, depois de medir a hora de publicação do arquivo mensal de restrição do ONS em mais dias, que este estudo não mede). Se não vale, fica **descritiva**.

#### Leitura da relação com o plano do ONS (descritiva, regra fixada antes)

- **"O corte realizado torna V redundante"** se ACV contra AC tiver limite inferior do IC 95 % ≤ 0 **e** a estimativa pontual de AC contra AV for ≥ 0.
- **"V acrescenta ao corte realizado"** se ACV contra AC tiver limite inferior do IC 95 % > 0.
- Fora desses dois casos: **inconclusivo**.

Nenhuma dessas leituras decide sombra ou promoção; elas informam a declaração futura da `plan_cut_state` (H81), que não é alterada por este estudo.

#### Ressalvas declaradas antes

- **Safra do corte:** o ONS reprocessa meses antigos do conjunto de restrição (todo 2024-04..2026-05 em 2026-10-05; `ons_curtailment`, cabeçalho). O estudo vê a versão consolidada; uma emissão ao vivo veria a primeira publicação de D−1. **O corte realizado também tem risco de safra**, diferente do do plano (H81: ~5 % dos arquivos do plano regravados depois de começado o dia-alvo); nenhum dos dois é medido aqui.
- **Defasagem de publicação** medida num dia só (D−1 inteiro publicado às 12:07 BRT de D, 2026-10-13): o braço ACl2 descreve a sensibilidade, e uma sombra usaria a defasagem que a medida de pontualidade justificar.
- **Placebos e sazonalidade:** AC1 e AC3 também mudam a estação do doador (um e três meses); um ganho de AC contra eles mistura o valor do corte recente com o do mesmo nível sazonal. Isso é aceito: o portão pergunta se o recente vale mais que o passado, não isola a sazonalidade.

### Vazamento: testes exigidos antes de qualquer número

Todos vistos primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_ne_points_cut.py`:

1. **Doador.** O dia doador de AC1 e AC3 bate com os exemplos acima, calculados à mão, e é sempre ≤ D − 30 dias (AC1) e ≤ D − 89 dias (AC3).
2. **Os placebos são do passado.** As colunas de AC1 e AC3 em D são as de AC no dia doador; corromper o corte a partir de D − 30 dias não as muda; uma versão com o doador a menos de 30 dias de D é apanhada pela guarda de ponto no tempo.
3. **Envenenamento do futuro no walk-forward, tolerância zero.** Corromper o realizado depois do corte do mês, o NWP, os índices e o corte posteriores deixa os quantis de AC e de AC1 (brutos, intervalo e grade densa) de todos os dias de emissão até D idênticos; corromper a partir de D−2 os muda.
4. **A produção fica intacta:** P é `operational_d1.walk_forward` bit a bit, A é o walk-forward da H50 bit a bit, e rodar o estudo não altera os quadros; AC usa `ne_gefs_potential.cut_columns` sem mudança.
5. **Rede.** `describe` passa por `ne_wind_points_plan.real_world` (que recusa toda conexão) antes de ler qualquer dado.

### Família de Holm da promoção (política do ledger, item 6)

A incumbente equivalente é a sombra **`ne_points`** (A). AC só entraria na família de promoção se G108 valesse **e** vencesse A em 2026-01-01..2026-10-12 com IC 95 % > 0 em CRPS completo **e** em RMSE do q50. Relatado, não declarado.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12, inclusive o G108; os descritivos; qualquer variante derivada depois de ver o resultado (outras colunas do corte, outra janela do rastro, outro doador, outra defasagem, o corte e o plano juntos como primário, as usinas, a solar): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda `src/`, `config/`, workflows, a emissão ou o site. Não declara sombra. Não acessa a rede. Não reajusta nada depois de ver resultado.

### Como rodar (a criar depois do commit deste registro)

```
NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 python scripts/experiments/ne_points_cut.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/ne_points_cut.py --stage describe` em 2026-10-24. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a variante vira candidata a sombra (portão G108), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. O item 1 (AC contra A) já tinha sido visto na H107. Os testes do pré-registro (`tests/experiments/test_ne_points_cut.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número. Caches de NWP lidos como estão e toda conexão recusada.

Insumos: o quadro de produção e o dos pontos da H50 (22631 linhas), o realizado até 2026-10-12 23:00:00-03:00, o corte do ONS de 2021-10-01 00:00:00-03:00 a 2026-10-12 23:00:00-03:00, 746 arquivos do plano do ONS, a capacidade SIGA e o calibrador de produção. Load médio de 1 / 5 / 15 min no início e no fim: [5.71, 6.96, 6.71] / [5.33, 6.16, 6.41].

### Verificações

- **Igualdade:** P contra o cache de produção 17622 linhas, |Δ| máx. 0.00e+00; A contra `operational_d1_preds_points_A.parquet` 17622 linhas, |Δ| máx. 0.00e+00 → reproduzem.
- Horas pontuadas: 15414 em 646 dias (2025-01-01..2026-10-11), as mesmas em todos os braços.

### Braços

| braço | CRPS (MW) | RMSE q50 (MW) | cobertura 80 % | largura (MW) | P(y ≤ q50) | PIT |
|---|---|---|---|---|---|---|
| P | 1121.7 | 2106.9 | 0.803 | 5032 | 0.614 | 0.0380 |
| A | 994.4 | 1918.0 | 0.799 | 4376 | 0.623 | 0.0408 |
| AC | 960.5 | 1812.9 | 0.799 | 4285 | 0.587 | 0.0271 |
| AC1 | 981.3 | 1873.1 | 0.798 | 4337 | 0.616 | 0.0355 |
| AC3 | 978.4 | 1862.7 | 0.800 | 4308 | 0.617 | 0.0410 |
| ACl2 | 964.3 | 1826.7 | 0.798 | 4292 | 0.602 | 0.0308 |
| AV | 960.6 | 1820.9 | 0.801 | 4264 | 0.615 | 0.0357 |
| ACV | 937.0 | 1748.2 | 0.799 | 4184 | 0.580 | 0.0253 |

| comparação | CRPS (IC 95 %) | RMSE q50 | CRPS 2025 | CRPS 2026 |
|---|---|---|---|---|
| AC vs A | +3.41 % [+2.16; +4.74] | +5.48 % [+3.97; +6.98] | +2.29 % [+0.65; +3.82] | +5.03 % [+3.11; +6.81] |
| AC vs AC1 | +2.13 % [+0.84; +3.38] | +3.21 % [+1.70; +4.51] | +1.36 % [-0.37; +3.15] | +3.24 % [+1.79; +4.60] |
| AC vs AC3 | +1.83 % [+0.58; +2.91] | +2.67 % [+1.18; +3.95] | +1.34 % [-0.44; +2.79] | +2.57 % [+0.70; +4.54] |
| AC1 vs A | +1.31 % [+0.43; +2.17] | +2.34 % [+1.23; +3.38] | +0.94 % [-0.14; +2.04] | +1.85 % [+0.26; +3.23] |
| AC3 vs A | +1.61 % [+0.62; +2.78] | +2.88 % [+1.67; +4.23] | +0.97 % [-0.20; +2.30] | +2.53 % [+0.50; +4.51] |
| ACl2 vs AC | -0.40 % [-1.44; +0.57] | -0.76 % [-1.93; +0.44] | +0.97 % [-0.18; +2.19] | -2.42 % [-3.95; -0.90] |
| AV vs A | +3.40 % [+2.21; +4.48] | +5.06 % [+3.69; +6.51] | +3.08 % [+1.70; +4.61] | +3.86 % [+1.75; +5.86] |
| AC vs AV | +0.01 % [-1.30; +1.27] | +0.44 % [-1.14; +1.96] | -0.82 % [-2.81; +0.97] | +1.21 % [-0.34; +2.56] |
| ACV vs AC | +2.44 % [+1.61; +3.35] | +3.57 % [+2.52; +4.69] | +3.16 % [+2.33; +4.03] | +1.37 % [-0.28; +3.34] |
| ACV vs AV | +2.45 % [+1.32; +3.68] | +3.99 % [+2.61; +5.29] | +2.38 % [+0.71; +3.93] | +2.56 % [+1.19; +4.19] |
| A vs P | +11.35 % [+6.12; +15.47] | +8.97 % [+3.04; +13.93] | +10.56 % [+2.75; +16.77] | +12.47 % [+7.18; +17.42] |
| AC vs P | +14.38 % [+9.99; +18.04] | +13.95 % [+8.91; +18.17] | +12.61 % [+6.04; +18.17] | +16.87 % [+11.97; +21.11] |

### Portão G108

1 AC contra A com IC 95 % > 0 vale; 2 AC contra AC1 com IC 95 % > 0 vale; 3 AC contra AC3 com IC 95 % > 0 vale; 4 2026 contra A pontual ≥ 0 vale; 5 RMSE do q50 contra A ≥ 0 vale; 6 cobertura 0,80 ± 0,02 e PIT ≤ A + 0,01 vale; 7 igualdade (P e A) vale.

**Resultado de G108:** **vale**: AC é **candidata a sombra** `ne_points_cut` (declarar é decisão do Tier 1, depois de medir a hora de publicação do corte do ONS em mais dias).

<!-- G108 {"family": true, "holds": true, "items": {"1_crps": true, "2_month": true, "3_quarter": true, "4_2026": true, "5_rmse": true, "6_calib": true, "7_equality": true}, "plan": "acrescenta"} -->

### Checagem do item 6 da política (contra a `ne_points`, A)

Recorte 2026-01-01..2026-10-12 (281 dias): AC contra A CRPS +5.03 % [+3.11; +6.81], RMSE +7.56 % [+4.79; +10.15] → entraria na família.

### O corte realizado e o plano do ONS (leitura descritiva fixada no registro)

ACV contra AC +2.44 % [+1.61; +3.35]; AC contra AV +0.01 % [-1.30; +1.27]; AV contra A +3.40 % [+2.21; +4.48] → **V acrescenta** ao corte realizado (ACV contra AC com IC > 0).

### Métricas padrão contra o ONS (descritivas, `standard_metrics.py`)

NMAE do q50 em % da capacidade SIGA da data-alvo; corte = corte do NE > 1 % da capacidade (o realizado do dia-alvo, estratificação depois do fato); diferenças em pontos percentuais com IC 95 % de bloco de 7 dias (negativo = o primeiro erra menos). O `val_programado` sai ~7 h depois da emissão das 13:00.

| horas | n horas (dias) | NMAE P | NMAE A | NMAE AC | NMAE AV | NMAE ACV | NMAE ONS prog | AC − A | AC − ONS | ACV − AC | AV − A |
|---|---|---|---|---|---|---|---|---|---|---|---|
| todas | 15366 (644) | 5.08 % | 4.57 % | 4.35 % | 4.37 % | 4.20 % | 3.61 % | -0.23 pp [-0.31; -0.15] | +0.74 pp [+0.47; +1.04] | -0.14 pp [-0.19; -0.10] | -0.20 pp [-0.27; -0.14] |
| com corte | 10440 (602) | 4.82 % | 4.71 % | 4.45 % | 4.44 % | 4.22 % | 3.24 % | -0.26 pp [-0.35; -0.18] | +1.21 pp [+0.88; +1.59] | -0.22 pp [-0.28; -0.17] | -0.27 pp [-0.35; -0.20] |
| sem corte | 4926 (461) | 5.64 % | 4.30 % | 4.13 % | 4.23 % | 4.16 % | 4.40 % | -0.16 pp [-0.28; -0.06] | -0.27 pp [-0.52; -0.00] | +0.03 pp [-0.02; +0.07] | -0.06 pp [-0.13; +0.00] |

### Descritivas (não decidem)

Importância no último ajuste de AC (mês 2026-10-01, 71 colunas): `cut_frac_last` 2.4 % (posição 10), `cut_frac_30d` 2.5 % (posição 9); as oito maiores: `same_hour_d1` 22.2 %, `nwp_ifs_wind_speed_100m_idx_s` 9.8 %, `nwp_ifs_wind_speed_100m_idx_n` 5.7 %, `nwp_wind_speed_100m_idx_s` 4.0 %, `nwp_icon_wind_speed_100m_idx_n` 3.7 %, `same_hour_d7` 3.6 %, `dow` 3.5 %, `doy_sin` 3.0 %.

### Leitura e ressalvas (escritas depois dos números; não decidem)

- **2ª execução** byte a byte igual (o documento, salvo a linha do load, e `gate.json`). AC reproduz o AC da H107 e AV reproduz o AV da H100 ao centésimo.
- **O recente e o nível.** AC1 e AC3 também vencem A (+1,31 % [+0,43; +2,17] e +1,61 % [+0,62; +2,78]): cerca de 40 % do ganho de AC é o nível estável do regime do corte; o incremento do corte recente (AC contra os placebos, cerca de 2 pp) tem IC > 0 no período inteiro e em 2026, mas **em 2025 os dois ICs incluem 0** (+1,36 % [−0,37; +3,15]; +1,34 % [−0,44; +2,79]). A evidência do "recente" vem de 2026. AC3 não isola a estação (registro, "Ressalvas"); um placebo de nível da mesma estação (D − 12 meses) seria outro registro.
- **Defasagem.** O ano que sustenta os itens 2 e 3 é o ano em que a defasagem 2 custa ACl2 contra AC −2,42 % [−3,95; −0,90]: se o arquivo do ONS não tiver D−1 completo às 13:00, o ganho de 2026 cai pela metade. A pontualidade (medida num dia só) decide a declaração.
- **Safra (pós-hoc, rotulado assim; dos `arm_*.parquet` e `dense_*.npy` gravados, sem rerodar).** Nas emissões de 2026-07-01..2026-10-12 (103 dias; as colunas só leem meses de 2026-06 em diante, fora do reprocessamento de 2026-10-05, o que não garante que sejam a primeira publicação; o treino continua no consolidado): AC contra A +7,30 % [+3,69; +10,34], contra AC1 +3,48 % [+1,07; +5,58], contra AC3 +2,39 % [+0,11; +5,14], ACl2 contra AC −2,00 % [−4,34; +0,40]. O ganho não depende dos meses reprocessados.
- **ACV** (corte + plano) é o melhor braço (CRPS 937,0 MW; contra AC +2,44 % [+1,61; +3,35]), mas é descritivo e derivado: como primário é outro registro.
- **Revisão** fable-advisor: OK com ressalvas (relato e ordem da declaração); recomenda medir a pontualidade da publicação do corte antes de declarar e fixar antes o comportamento se o arquivo atrasar.

## Desvio do pré-registro

Escrito em 2026-10-24, **antes** de qualquer número novo desta hipótese (nenhum braço rodou com dado real). A seção "## Pré-registro" não muda (sha256 `e899c97fc01b…ef7d77`). São leituras que o texto deixou ao código; nenhuma muda o método, os braços, as métricas ou o portão.

1. **AV.** O walk-forward de AV é `operational_d1.walk_forward` com os parâmetros de produção sobre `ne_wind_points_plan.plan_frame`, o mesmo que a H100 chama por `ne_ensemble_control.walk_forward_with(fav, feats, None)`; ACV junta as duas colunas do corte ao mesmo quadro (as linhas, a ordem e o índice são os do quadro dos pontos, conferidos por `plan_frame`).
2. **Testes acrescentados** além dos exigidos: os quadros de AC1, AC3 e ACl2 são o quadro dos pontos com as colunas do doador (ou da defasagem 2), e a regra da leitura do plano é a do registro.
3. **Mutantes** (cada um deixa `tests/experiments/test_ne_points_cut.py` vermelho; o código foi restaurado depois, 18 testes verdes): M1 sem a regra dos 30 dias no doador de AC1 (6 falhas); M2 AC3 a um mês (8); M3 a guarda do placebo contra D − 1 em vez de D − 31 (1); M4 AC1 com as colunas do próprio AC (1); M5 ACV sem o plano (1); M6 ACV sem as colunas do corte (1); M7 item 2 do portão contra A (1); M8 regra do plano invertida (1); M9 o placebo com as colunas de D no lugar das do doador (3).

## Decisões em aberto para o autor (não decididas)

Acrescentado em 2026-10-24, depois do resultado; não muda o pré-registro (sha256 `e899c97fc01b…ef7d77`).

1. **Pontualidade antes da declaração.** Desde o commit do registrador (`scripts/archive_ons_detail.py`, `data/ons_detail/punctuality/<D-1>.json`, na corrida das ~13:20 BRT), cada dia guarda o `Last-Modified` do arquivo mensal do corte e se D−1 23:30 já estava no fim do arquivo. Quantos dias medir antes de declarar `ne_points_cut` (sugestão da revisão: 10 a 14) e que fração de dias "no prazo" (`Last-Modified` ≤ 13:00 BRT de D com D−1 completo) basta.
2. **Comportamento da sombra se o arquivo de D−1 não estiver completo às 13:00:**
   - **fail-closed:** a sombra não emite no dia (o placar prospectivo mede só os dias no prazo; dias faltantes contam como faltas da variante);
   - **defasagem 2:** a sombra emite com as colunas de D−2 (o ACl2 mostra o custo: −2,42 % em 2026, no desenvolvimento) e marca o dia;
   - **NaN:** a sombra emite com as duas colunas vazias (o LightGBM segue o ramo do valor ausente, que o treino quase nunca viu: comportamento não medido).
   A escolha muda o que o placar prospectivo mede e tem de ser fixada **na declaração**, antes do primeiro dia.
3. **Primeira safra do corte (conteúdo, não só pontualidade).** O registrador de pontualidade mede quando o arquivo sai, não o que ele diz; a revisão independente apontou isso como bloqueio da declaração, porque os modelos treinam no arquivo consolidado (o ONS regrava o mês de D−1 e o anterior, e reprocessou tudo em 2026-10-05). Por isso a corrida das ~13:20 BRT passa a gravar também, a partir da primeira execução com esse código, `data/ons_detail/punctuality/<D-1>_cut_ne.parquet`: as linhas do NE de D−1 do `RESTRICAO_COFF_EOLICA_AAAA_MM.csv` como estavam na primeira cópia (`timestamp`, `gen_mw`, `cut_mw`, pelo mesmo `read_month` dos modelos), gravação única, com URL, `Last-Modified`, ETag, sha256, hora da busca e `slots` (meias horas de D−1 presentes). Dias anteriores à primeira execução não têm safra e não podem ser reconstruídos. **Depois de 30 dias de safra**, comparar para cada dia, contra o mesmo dia no arquivo consolidado baixado então: `cut_frac_last` (corte de D−1 sobre o potencial do dia) e `cut_frac_30d` (a mesma razão nos 30 dias que terminam em D−1, com cada dia na sua primeira safra contra o consolidado), a diferença (média, mediana, p95 em módulo, maior), a fração de dias com `slots` < 48 e a de dias com sha256 diferente; e, se a diferença não for desprezível, refazer o placar da H108 com as colunas da primeira safra nos dias cobertos. Que tamanho de diferença basta para declarar é decisão do autor (não fixada aqui).
4. **ACV** (corte + plano) como primário de um registro novo (H109, com placebo próprio), a decidir junto da declaração da `plan_cut_state` (H81), por volta de 2026-11-17.

## Revisão independente (2026-10-25)

Revisão só de leitura pelo `fable-advisor` (modelo Fable 5), pedida pelo orquestrador antes de qualquer declaração, sobre `docs/results/ne_points_cut.md` + `scripts/experiments/ne_points_cut.py` (H108) e `docs/results/ne_wind_full_v2.md` + `scripts/experiments/ne_wind_full_v2.py` (H111), com os testes. Não rodou código.

- **Veredito:** H108 sólida com ressalvas; H111 sólida com ressalvas, mais fortes. Sem vazamento temporal no código; placebos fazem o que dizem (`past_columns` e `past_plan` recusam doador a menos de 30 dias; o plano de D vem de `dat_programacao` = D, nunca D+1); P e A bit a bit nas mesmas 15 414 horas.
- **Alta (bloqueia a declaração, não o estudo):** a safra do corte não era observável. O registrador de pontualidade fazia só HEAD + 4 kB do CSV mensal não-detail que alimenta `cut_frac_*`. Correção feita: `scripts/archive_ons_detail.py::record_cut_vintage` grava write-once as linhas NE de D−1 da primeira safra (merge `6067ba8`); a comparação primeira safra × consolidado depois de 30 dias decide.
- **Média:** a safra do plano (cerca de 5 % dos arquivos regravados depois de começado o dia-alvo) tem direção que infla ACV contra AC; com o marginal de 2026 em +1,37 % [−0,28; +3,34], ACV não deve ser declarada antes da paridade do plano (~2026-11-17). Recomendação para a decisão em aberto: declarar AC (`ne_points_cut`) quando a pontualidade e a safra estiverem medidas; ACV, no máximo, fora da família até a paridade; não declarar as três (AC, ACV e `plan_cut_state`).
- **Média:** durabilidade dos braços (os da H108 se perderam com o worktree): os da H111 foram copiados para `data/processed/ne_wind_full_v2/` do checkout principal com `SHA256SUMS` (fora do git). Proveniência: o `gate.json` não grava o sha256 dos CSVs do corte nem dos xprev lidos (a fazer na próxima execução).
- **Baixa:** o controle vermelho da H108 não isola o corte de D−1 (coberto indiretamente pela H107 e pela H111); na H111 os itens 1 e 2 do portão são o mesmo teste, porque ACVp ≈ AC.
