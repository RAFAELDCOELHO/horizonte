# Eólica do NE: os pontos da H50 e o IFS ENS da H76 + H90 juntos (H97)

## Pré-registro

Escrito em 2026-10-24 **antes** de qualquer código deste estudo e de qualquer número desta hipótese. Antes do congelamento só se leram código e documentos: `docs/results/ne_nwp_points.md` (H50), `docs/results/ne_ens_members.md` (H90), `docs/results/ne_bottom_up.md` (H93), `docs/results/ne_ifs_ens.md` (H76), `scripts/experiments/ne_nwp_points.py` (`build_points_frame`, `read_index`, `evaluate`), `scripts/experiments/ne_ens_members.py` (`member_winds`, `month_columns`, `mos_walk_forward`, `equality`), `scripts/experiments/ne_ifs_ens.py` (`ens_features`, `attach`, `deliver`), `scripts/experiments/ne_bottom_up.py` (`standard`), `scripts/train_shadow.py` (`points_window_frame`), `scripts/experiments/ne_ensemble_control.py` (`holm`) e `scripts/experiments/algo_gate.py`. Os únicos arquivos de dado abertos foram os de referência das igualdades, só para contar linhas e tirar sha256 (abaixo); nenhum modelo foi ajustado, nenhuma coluna do IFS ENS foi calculada sobre o quadro dos pontos, e nenhum CRPS, RMSE, cobertura, PIT ou NMAE de qualquer braço deste registro foi calculado. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo (`scripts/shadow.py scoreboard`), com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** (item 7), antes do código. Regra do sha256 do texto: da linha `## Pré-registro` até a linha anterior a `## Resultado` ou a `## Desvio do pré-registro` (a primeira que houver, ou o fim do arquivo), sem as quebras de linha finais (`algo_gate.prereg_sha`).

O estudo tem uma só parte, **H97a**, retrospectiva e de desenvolvimento, que decide só se a união vira **candidata a sombra**. Uma sombra prospectiva pediria a sua própria declaração e o seu próprio registro, por quem a declara (Tier 1); este estudo não declara nada.

### Origem da hipótese, e o que ela já viu

Na eólica do NE, duas famílias de features passaram separadas no desenvolvimento, as duas contra a mesma produção P:

1. **Os pontos (H50, sombra `ne_points` ativa desde 2026-10-18):** 9 índices regionais de vento a 100 m (GFS, IFS 0,25°, ICON × regiões `n`, `c`, `s`) ponderados pela capacidade SIGA de 18 células de parques; CRPS completo +11,35 % [+6,12; +15,47] contra P (`ne_nwp_points.md`). A H93 (`ne_bottom_up.md`) mediu o vento cru dos mesmos 18 pontos (54 colunas, braço A da H93) num modelo agregado, +12,44 % [+7,37; +16,86]; **aquele A não é o A deste registro** (aqui são os 9 índices da H50, a receita da sombra).
2. **O IFS ENS (H76 + H90):** as 12 colunas de momentos do vento por sítio da H76 e as 5 colunas `mos_*` da curva de potência membro a membro da H90 (braço EG): +5,18 % [+2,91; +7,51] contra P e +3,20 % [+1,48; +4,78] contra E (`ne_ens_members.md`); candidata a sombra `ne_ens_mos`, não declarada.

Na definição padrão (horas sem corte, NMAE em % da capacidade), já registrada: P 5,64 %, EG 5,03 % (número passado pelo Tier 1 neste pedido; não está em `ne_ens_members.md`), A da H93 4,16 %, ONS `val_programado` 4,40 % (`ne_bottom_up.md`). As duas famílias atacam o mesmo erro (a representatividade dos 3 sítios de produção), por caminhos diferentes: os pontos põem o vento **onde a capacidade está**, com os NWPs determinísticos; o ensemble traz a **incerteza** e a curva de potência, mas só nos 3 sítios de produção. Não se sabe se os ganhos se somam ou se se sobrepõem: nenhum modelo com as duas famílias juntas foi ajustado.

Consequências, declaradas antes: o período já foi usado pela H50, H76, H82, H90 e H93 com estes mesmos dados, e o recorte de 2026 foi visto por todas elas; o portão G97 é **necessário, nunca suficiente**, e por isso exige vencer as duas incumbentes (A e EG), não só a produção.

### Hipótese

Na eólica do NE, juntar num só modelo as features de produção, os 9 índices regionais da H50 e as 17 colunas do IFS ENS (12 da H76 + 5 da H90) reduz o CRPS completo da D+1 contra cada família sozinha (A e EG) e contra a produção, sem ser um efeito de colunas quaisquer (placebo).

### Série

Só `ne_eol` (eólica agregada do NE, `ons_hourly`), alvo D+1 00 a 23 h, emissão em D 13:00 BRT. Tudo em UTC−3 (Fortaleza). A solar e as usinas ficam **fora**. Uma célula: **m = 1** na família de promoção; dentro do portão, a família F97 tem m = 4 (abaixo).

### Dados (nada é baixado)

- **Quadro de produção** (braços P e EG): `recency_weights.ne_world("eol")` (`operational_d1._multi_frames`, GFS + IFS + ICON, lacunas de NWP descartadas), com `y`, `scale` e a capacidade SIGA do dia de emissão; caches de NWP lidos como estão.
- **Quadro dos pontos** (braços A, EGA e EGAp): exatamente o da H50, `ne_nwp_points.evaluate` passo a passo: `load_generation`, `read_cache` de `NWP_MODEL` e de `EXTRA_MODELS` em `NE_LOCATIONS`, `read_index()` (o cache commitado `data/operational/nwp_cache/<modelo>/idx_<região>`), `build_points_frame` (o construtor de produção com o mesmo `assert_point_in_time`), `drop_nwp_gaps` com a lista de features de A e depois só os dias de emissão ≥ `NWP_TRAIN_START` (2024-03-01). Os pontos são os `POINTS` fixos do código da H50.
- **IFS ENS:** os arquivos já gravados em `data/raw/ifs_ens/runs/` pela H76 (dynamical.org, u e v a 100 m de cada um dos 51 membros, prazos 24..54 h, nos pontos de grade de Fortaleza, Mossoró e Caetité), lidos por `ne_ifs_ens.load_raw` / `member_speeds`; só a corrida das **00 UTC de D**, prazos 27..51 h, interpolação membro a membro (`ens_features`, `member_winds`), como na H76 e na H90. Corrida ausente deixa as colunas NaN.
- **ONS** (definição padrão, descritiva): `standard_metrics.ne_ons("eol")` (`val_previsao` e `val_programado`, mapeamento congelado da H61) e o corte do ONS de `data/raw/ons_curtailment`.
- **Sem rede:** `NEML_NWP_OFFLINE=1` e `standard_metrics._forbid_network()` (toda conexão recusada) antes de ler qualquer quadro. Uma tentativa de rede para o estudo.
- **Referências das igualdades** (só contadas e com sha256 tirado nesta sessão; nenhum número de métrica lido):
  - P: `data/processed/operational_d1_preds_eol_b_mnwp.parquet`, sha256 `8e85fe1969fc8e5e3c105cf414318e156466a3e08628092253ce34e83b38ac75`;
  - A: `data/processed/operational_d1_preds_points_A.parquet` (o walk-forward cru do braço A gravado pela H50, 17 622 linhas, dias de emissão 2024-10-01..2026-10-11), sha256 `a309a245808762b4101f60bbc6c1440645bd87db76407e7d99268f7098aff5e9`;
  - EG: `data/processed/ne_ens_members/arm_EG.parquet` e `dense_EG.npy` gravados pela H90a, sha256 `1c9cd1aa35e7703ddea9779b0b5805d52a560085676da8b9deca7e9cb202274c` e `5099a7139ea0fdf5fd513923f1011bb8c7ffaa162dcf5da00c0cbad647566f89`.

### A receita (fixada aqui; mudar qualquer item é outro nome e outro registro)

1. **As colunas.** `idx` = as 9 colunas da H50 (`ne_nwp_points.index_features()`); `ens` = as 12 colunas da H76 (`ne_ifs_ens.ENS_COLS`), juntadas por (dia de emissão, hora) com `attach`; `mos` = as 5 colunas da H90 (`ne_ens_members.MOS_COLS`), refeitas a cada mês M por `ne_ens_members.month_columns` (curva de potência com os parâmetros fixos da H90, `CURVE_PARAMS`; ajuste nas linhas de treino do mês M do **quadro do braço**, cada linha replicada pelos 51 membros; ajuste cruzado em 5 blocos contíguos para as linhas de treino; curva de todas as linhas para o mês pontuado). Nos braços EGA e EGAp o quadro é o dos pontos: as linhas de ajuste da curva são as linhas de treino desse quadro (as que `drop_nwp_gaps` deixou).
2. **O modelo.** `operational_d1.fit_month_model` (o `D1QuantileModel` de produção, `models.d1._PARAMS` sem ajuste, grade de quantis de produção), refit mensal walk-forward desde 2024-10 (`WARMUP_START`), treino com `issue_date` ≥ `NWP_TRAIN_START` e `target_time` ≤ `obs_cutoff(M)`; nenhum ajuste, nem o da curva, vê o mês que pontua.
3. **A entrega.** `ne_ifs_ens.deliver` em todos os braços: o calibrador de produção (`CALIBRATOR["eol"]` = `mondrian_median_aci`) sobre os resíduos do **próprio braço**, grade alinhada de 99 níveis, e q50, intervalo e grade recortados a [0, capacidade SIGA da eólica do NE no dia de emissão]. Cada braço tem a sua caminhada do conformal (aquecimento desde 2024-10-01).
4. **Parâmetros livres escolhidos com dados: 0.**

### Braços

- **P** = produção: `operational_d1.walk_forward` sobre o quadro de produção com as features de produção; tem de reproduzir o cache de P **bit a bit** (q0.1, q0.5 e q0.9 crus, |Δ| máx. 0, nenhuma linha faltante em nenhum lado).
- **A** = P + `idx` (a H50, a receita da sombra `ne_points`): `walk_forward` sobre o quadro dos pontos; tem de reproduzir o A gravado pela H50 **bit a bit** (q0.1, q0.5 e q0.9 crus, |Δ| máx. 0, nenhuma linha faltante em nenhum lado).
- **EG** = P + `ens` + `mos` (a H90): `ne_ens_members.mos_walk_forward` sobre o quadro de produção; tem de reproduzir o EG gravado pela H90a **bit a bit** (q0.1, q0.5, q0.9, `conf_lo` e `conf_hi` entregues e a grade densa, |Δ| máx. 0, nenhuma linha faltante).
- **EGA** (primário) = P + `idx` + `ens` + `mos` (26 colunas a mais que P), sobre o quadro dos pontos.
- **EGAp** (placebo) = EGA com as **17 colunas do ensemble** (`ens` + `mos`) trocadas por outro dia pela regra da H90 (`sol_twostage.placebo_days`: semente 0, doador do mesmo mês-calendário, as 24 horas e as 17 colunas de um dia vêm juntas do dia doador), no treino e na previsão de cada mês; as 9 colunas `idx` **não** são trocadas. Mede se o ganho de EGA sobre A vem do ensemble do **próprio dia**.

Se qualquer igualdade falhar, o estudo para antes de calcular EGA e EGAp e o defeito é relatado (nenhum número de portão).

**Linhas pontuadas:** dias de emissão **2025-01-01..2026-10-12**, as horas (dia de emissão, hora) que **todos** os cinco braços têm, com `y`, q50, intervalo entregue e grade densa finitos em todos (a eólica não tem filtro de horas de dia).

### H97a: retrospectiva (desenvolvimento, sem veredito)

#### Métricas

- **Primária:** ganho relativo do **CRPS completo** (99 níveis, distribuição alinhada e recortada) `1 − CRPS_EGA / CRPS_ref`, IC de bloco móvel de 7 dias (1000 sorteios, semente 0, `algo_gate.block_skill_ci`), nos níveis do Holm abaixo.
- **Secundárias:** ganho do RMSE do q50 (IC 95 %, `models.d1.block_bootstrap_skill`); os ganhos em 2025 e em 2026 separados; cobertura do intervalo entregue de 80 %; largura; P(y ≤ q50); PIT de 10 classes (`evaluation.probabilistic.pit_values`, semente 0, e `algo_gate.pit_max_dev`).
- **Descritivas (não decidem):** A, EG e EGAp contra P (A e EG devem repetir a H50 e a H90); EGAp contra A; a **soma dos ganhos**: o ganho de EGA contra P ao lado de `g(A) + g(EG) − g(A)·g(EG)` (o que daria se os dois erros relativos se multiplicassem, `1 − (1 − g_A)(1 − g_EG)`) e de `max(g_A, g_EG)`, todos contra P (leitura: perto do produto = se somam; perto do máximo = se sobrepõem); a importância (ganho, somada nos três quantis) dos grupos `idx`, `ens` e `mos` no último ajuste de EGA.
- **Definição padrão (descritiva, `scripts/experiments/standard_metrics.py`):** NMAE e NRMSE em % da capacidade no momento (curva ANEEL SIGA, `standard_metrics.siga_capacity`) da mediana entregue de todos os braços e do ONS `val_previsao` e `val_programado` (`standard_metrics.ne_ons`), nas linhas pontuadas em que o ONS existe, em todas as horas, **com corte e sem corte** (corte > 1 % da capacidade, `standard_metrics.cut_state`), IC 95 % de bloco de 7 dias (`standard_metrics.score`), e as diferenças EGA − A, EGA − EG, EGA − P, EGA − `val_previsao`, EGA − `val_programado` e A − `val_programado`. Não entram no portão (bater o ONS seria outra hipótese).

#### Família F97 (Holm, m = 4, forma de intervalos)

Quatro hipóteses nulas, todas no CRPS completo de EGA: **(a)** contra A, **(b)** contra EG, **(c)** contra P, **(d)** contra EGAp. Holm descendente na forma de intervalos (`ne_ensemble_control.holm`): no passo j (j rejeitadas até ali), toda hipótese restante com limite inferior do IC de nível `1 − 0,05 / (4 − j)` acima de 0 é rejeitada; níveis 98,75 %, 98,33 %, 97,5 % e 95 %. Os níveis valem só para o portão; o relato dá também os IC de 95 %.

#### Portão G97 (vira candidata a sombra?)

Calculado por `scripts/experiments/ne_wind_union.py --stage describe`, a criar depois do commit deste registro. Vale se, ao mesmo tempo:

1. **Soma às duas famílias e à produção:** as quatro hipóteses de F97 rejeitadas (EGA melhor que A, que EG, que P e que o placebo EGAp, cada uma com o limite inferior do IC do seu nível de Holm > 0);
2. **Item 6 da política, contra a melhor incumbente:** estimativa pontual do ganho de CRPS completo de EGA contra **A** no recorte 2026-01-01..2026-10-12 ≥ 0. A incumbente fixada é **A**: é a sombra ativa (`ne_points`) e a mais forte das duas no desenvolvimento (A +11,35 % contra P; EG +5,18 %); EG é só candidata;
3. **RMSE do q50:** ganho pontual de EGA contra A ≥ 0 **e** contra EG ≥ 0;
4. **Calibração:** cobertura do intervalo entregue de 80 % de EGA em **0,80 ± 0,02** **e** desvio máximo do PIT de 10 classes de EGA menor ou igual ao de A mais 0,01;
5. **Igualdade:** P, A e EG reproduzem as suas referências bit a bit (acima).

Não há ganho mínimo além dos IC. Se G97 vale, EGA é **candidata a sombra** (rótulo máximo; nada é declarado por este estudo). Se não vale, fica **descritiva** e nada é emitido. O resultado é gravado na seção "Resultado", por commit, antes de qualquer declaração.

### Família de Holm da promoção (política do ledger, item 6)

A incumbente equivalente é a sombra **`ne_points`** (A). EGA só entraria na família de promoção se G97 valesse **e** EGA vencesse A no recorte 2026-01-01..2026-10-12 com IC 95 % de bloco de 7 dias > 0 em CRPS completo **e** em RMSE do q50 (o recorte foi visto pela H50, H76, H82, H90 e H93, o que é declarado). Entrando, m passaria de m a m + 1 (11 no ledger, salvo declaração posterior); sem isso, fica descritiva. A checagem é reportada; nada é declarado por este estudo.

### Vazamento: testes exigidos antes de qualquer número

O código só pode produzir o portão depois de passarem estes testes, todos verificados primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_ne_wind_union.py`, sobre um mundo sintético:

1. **Envenenamento do futuro, tolerância zero.** Corromper o realizado depois do corte de produção do primeiro dia D de um mês, todo NWP determinístico e todo índice regional dos dias de emissão posteriores a D e as corridas do ensemble iniciadas depois das 00 UTC de D deve deixar as 26 colunas novas e os quantis de EGA (crus, intervalo e grade densa) de todos os dias de emissão até D **idênticos** (diferença zero). Envenenar a partir de D−2 deve mudá-los (o teste não é vazio).
2. **Controle vermelho permanente.** Uma versão que lê a corrida das 00 UTC de D+1 tem de ser apanhada pelo teste 1.
3. **Igualdades.** P é `operational_d1.walk_forward` bit a bit; A é `walk_forward` sobre o quadro dos pontos bit a bit; EG é `ne_ens_members.mos_walk_forward` bit a bit; o laço mensal de EGA, sem os índices e sobre o quadro de produção, reproduz o EG bit a bit (a mesma mecânica da H90); as funções de igualdade recusam uma diferença de 1e-9 e uma linha faltante.
4. **Placebo.** EGAp troca exatamente as 17 colunas do ensemble e nenhuma outra (nem os 9 índices), e muda a previsão.
5. **Os modelos não veem o mês pontuado:** cada ajuste do braço EGA só lê rótulos com `target_time` antes do início do mês que pontua; rodar o estudo não altera os quadros, o ensemble nem as listas de features.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12, inclusive o G97; A, EG e EGAp contra P, os recortes por ano, a soma dos ganhos, a importância e a definição padrão (descrevem, não decidem); qualquer variante derivada depois de ver o resultado (só `idx` + `mos`, só `idx` + `ens`, os 54 ventos crus da H93 no lugar dos índices, a curva de potência com os pontos como entrada, outros parâmetros, a soma por estado da H93, o bagging da H94, o plano de corte do ONS da H82): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda a emissão de produção, a receita, o calibrador nem a faixa servida da eólica do NE, nem `src/`, `config/`, workflows ou o site. Não declara sombra e não mexe em `config/shadow.toml`. Não baixa dado nem acessa a rede. Não aparece no site, no digest, nos endpoints nem em produto nenhum. Não reajusta nada depois de ver resultado. Não muda `config/eval_protocol.toml`.

### Fora do escopo

A solar do NE e as usinas; a soma por estado (H93); os 54 ventos crus dos pontos (A da H93); o plano de corte do ONS (H82); o AIFS ENS e o GEFS; a fonte ao vivo de uma eventual sombra (que precisaria das duas buscas ao vivo, a dos 18 pontos e a da `ne_ens`, e do ajuste cruzado da curva a cada refit).

### Leituras que o registro deixa ao código

- O formato do `gate.json` e dos arquivos de `data/processed/ne_wind_union/`.
- A forma exata das tabelas do relato.

### Como rodar (a criar depois do commit deste registro)

```
NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 .venv/bin/python scripts/experiments/ne_wind_union.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/ne_wind_union.py --stage describe` em 2026-10-24. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a união vira candidata a sombra (portão G97), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Caches de NWP lidos como estão (`NEML_NWP_OFFLINE=1`, `ne_solar_ens.offline`) e toda conexão de rede recusada (`standard_metrics._forbid_network`). Os testes do pré-registro (`tests/experiments/test_ne_wind_union.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número.

### Verificações

- **Igualdade P** (crus contra `operational_d1_preds_eol_b_mnwp.parquet`): 17622 linhas, 0 faltantes, |Δ| máx. 0.0e+00.
- **Igualdade A** (crus contra o A da H50, `operational_d1_preds_points_A.parquet`): 17622 linhas, 0 faltantes, |Δ| máx. 0.0e+00.
- **Igualdade EG** (entregue contra `ne_ens_members/arm_EG.parquet` da H90a, quantis e intervalo): 17622 linhas, 0 faltantes, |Δ| máx. 0.0e+00; grade densa contra `dense_EG.npy`: |Δ| máx. 0.0e+00 → as três reproduzem.
- Quadros: produção 67703 linhas (60 features), pontos 22631 linhas (69 features; 289 linhas tiradas por lacuna, como na H50); as features de P são as mesmas nos dois quadros: sim. EGA tem 86 features.
- Linhas cruas por braço: P 17622, A 17622, EG 17622, EGA 17622, EGAp 17622. Horas pontuadas: 15414 em 646 dias de emissão (2025-01-01..2026-10-11), as mesmas nos cinco braços. Linhas do quadro dos pontos na janela com alguma das 17 colunas NaN: 0.
- IFS ENS: 935 corridas 00 UTC de 2024-04-01 a 2026-10-22, 51 membros; realizado até 2026-10-12 23:00:00-03:00.
- Determinismo contra a execução anterior (quantis crus de `data/processed/ne_wind_union/raw_*.parquet`), |Δ| máx. por braço: P 0.0e+00, A 0.0e+00, EG 0.0e+00, EGA 0.0e+00, EGAp 0.0e+00. Carga média (1, 5, 15 min) no início 9,5 / 9,3 / 9,5 e no fim 6,6 / 7,6 / 8,5 (máquina compartilhada: emissão e outras frentes ao lado).

### Braços

Ganho = 1 − CRPS_braço / CRPS_ref (CRPS completo, 99 níveis, distribuição alinhada e recortada) ou 1 − RMSE_braço / RMSE_ref do q50, IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0). Cobertura, largura e P(y ≤ q50) do intervalo de 80 % entregue; PIT = desvio máximo do histograma de 10 classes para 0,10.

| braço | CRPS (MW) | RMSE q50 (MW) | CRPS vs P | RMSE vs P | CRPS 2025 vs P | CRPS 2026 vs P | cobertura | largura (MW) | P(y ≤ q50) | PIT |
|---|---|---|---|---|---|---|---|---|---|---|
| P | 1121,7 | 2106,9 | — | — | — | — | 0,803 | 5032 | 0,614 | 0,0380 |
| A | 994,4 | 1918,0 | +11,35 % [+6,12; +15,47] | +8,97 % [+3,04; +13,93] | +10,56 % [+2,75; +16,77] | +12,47 % [+7,18; +17,42] | 0,799 | 4376 | 0,623 | 0,0408 |
| EG | 1063,6 | 1979,8 | +5,18 % [+2,91; +7,51] | +6,03 % [+3,53; +8,88] | +6,03 % [+2,79; +9,29] | +3,97 % [+0,98; +7,07] | 0,803 | 4817 | 0,593 | 0,0308 |
| EGA | 986,4 | 1880,5 | +12,06 % [+7,99; +15,67] | +10,75 % [+6,26; +14,82] | +12,62 % [+7,06; +17,90] | +11,27 % [+6,10; +16,36] | 0,801 | 4372 | 0,611 | 0,0331 |
| EGAp | 993,0 | 1909,8 | +11,48 % [+6,62; +15,38] | +9,35 % [+3,76; +14,02] | +11,19 % [+3,65; +17,21] | +11,88 % [+6,84; +16,36] | 0,799 | 4372 | 0,621 | 0,0422 |

### Família F97 (Holm, m = 4, forma de intervalos, CRPS completo)

| hipótese | ganho [IC 95 %] | limite inferior nos níveis 98,75 / 98,33 / 97,5 / 95 % | 2025 | 2026 | RMSE q50 [IC 95 %] | rejeitada no passo |
|---|---|---|---|---|---|---|
| EGA contra A | +0,80 % [-1,45; +3,02] | -1,94 / -1,90 / -1,76 / -1,45 | +2,30 % [-0,70; +5,07] | -1,37 % [-4,12; +1,51] | +1,95 % [-1,21; +4,88] | não |
| EGA contra EG | +7,26 % [+3,52; +10,29] | 2,27 / 2,36 / 2,74 / 3,52 | +7,00 % [+1,20; +11,35] | +7,61 % [+3,58; +11,24] | +5,02 % [+0,70; +8,74] | 1 (98,75 %) |
| EGA contra P | +12,06 % [+7,99; +15,67] | 6,91 / 6,98 / 7,41 / 7,99 | +12,62 % [+7,06; +17,90] | +11,27 % [+6,10; +16,36] | +10,75 % [+6,26; +14,82] | 1 (98,75 %) |
| EGA contra EGAp | +0,66 % [-1,39; +2,78] | -2,08 / -1,96 / -1,82 / -1,39 | +1,60 % [-1,48; +4,62] | -0,69 % [-2,74; +1,69] | +1,54 % [-1,27; +4,27] | não |

Descritivas: A contra P CRPS +11,35 % [+6,12; +15,47], RMSE +8,97 % [+3,04; +13,93]; EG contra P CRPS +5,18 % [+2,91; +7,51], RMSE +6,03 % [+3,53; +8,88]; EGAp contra P CRPS +11,48 % [+6,62; +15,38], RMSE +9,35 % [+3,76; +14,02]; EGAp contra A CRPS +0,14 % [-0,75; +0,99], RMSE +0,43 % [-0,53; +1,29]; A contra EG CRPS +6,51 % [+1,39; +10,61], RMSE +3,12 % [-3,35; +8,74].

Itens de G97: 1 (F97: EGA contra A, EG, P e EGAp, as quatro rejeitadas no Holm) **não vale**; 2 (item 6: EGA contra A em 2026 ≥ 0) **não vale**; 3 (RMSE do q50 contra A e contra EG ≥ 0) vale; 4 (cobertura 0,80 ± 0,02 e PIT ≤ A + 0,01) vale; 5 (igualdades P, A e EG) vale.

**Resultado de G97:** **não vale**: a união fica **descritiva**, nada é emitido, nenhuma sombra é declarada.

<!-- G97 {"holds": false, "items": {"1_family": false, "2_item6": false, "3_rmse": true, "4_calib": true, "5_equality": true}, "family": false} -->

### Checagem do item 6 da política (família de Holm da promoção)

Recorte 2026-01-01..2026-10-12 (281 dias, 6654 horas), EGA contra A (a `ne_points`, incumbente fixada): CRPS -1,37 % [-4,12; +1,51], RMSE do q50 -2,00 % [-5,80; +1,71]; EGA contra EG (descritivo): CRPS +7,61 % [+3,58; +11,24]; EGA contra P (descritivo): CRPS +11,27 % [+6,10; +16,36]. A entrada pede G97 e os dois IC contra A > 0; não se cumpre: descritiva (`family = false`), m não muda.

### Descritivas (não decidem)

Soma dos ganhos (CRPS completo contra P): EGA 12,06 %; se os erros relativos de A e EG se multiplicassem, 15,94 %; o maior dos dois sozinho, 11,35 %.

Importância (ganho, somado nos três quantis) no último ajuste de EGA (mês 2026-10-01, 86 colunas): os 9 índices 17,8 %, as 12 colunas da H76 5,7 %, as 5 `mos_*` 38,7 %; as oito maiores: `mos_mean` 22,5 %, `mos_p10` 10,4 %, `nwp_ifs_wind_speed_100m_idx_s` 4,4 %, `mos_p50` 4,2 %, `nwp_ifs_wind_speed_100m_idx_n` 3,4 %, `doy_sin` 3,3 %, `dow` 3,1 %, `same_hour_d1` 2,9 %.

### Definição padrão (NMAE e NRMSE em % da capacidade SIGA no momento; descritiva)

Mediana entregue de cada braço e ONS nas horas pontuadas em que o ONS existe (cobertura mínima do mapeamento 1,000; último dia do ONS 2026-10-18). Corte = corte do ONS > 1 % da capacidade.

**Todas as horas.**

644 dias, 15366 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] |
|---|---|---|
| P | 5,08 % [4,85; 5,35] | 6,61 % [6,30; 6,96] |
| A | 4,57 % [4,32; 4,92] | 6,02 % [5,62; 6,57] |
| EG | 4,79 % [4,60; 4,99] | 6,20 % [5,96; 6,46] |
| EGA | 4,49 % [4,26; 4,79] | 5,90 % [5,56; 6,33] |
| EGAp | 4,56 % [4,30; 4,90] | 6,00 % [5,59; 6,55] |
| ONS `val_previsao` | 5,71 % [5,32; 6,14] | 8,12 % [7,47; 8,74] |
| ONS `val_programado` | 3,61 % [3,42; 3,80] | 4,75 % [4,49; 4,99] |

Diferenças (pontos percentuais da capacidade, IC 95 %; negativo = o primeiro erra menos):

- EGA − A: NMAE -0,08 pp [-0,20; +0,04], NRMSE -0,13 pp [-0,32; +0,05].
- EGA − EG: NMAE -0,30 pp [-0,46; -0,12], NRMSE -0,31 pp [-0,53; -0,01].
- EGA − P: NMAE -0,59 pp [-0,80; -0,38], NRMSE -0,71 pp [-1,01; -0,42].
- EGA − ONS `val_previsao`: NMAE -1,21 pp [-1,52; -0,90], NRMSE -2,22 pp [-2,66; -1,74].
- EGA − ONS `val_programado`: NMAE +0,88 pp [+0,60; +1,20], NRMSE +1,14 pp [+0,72; +1,60].
- A − ONS `val_programado`: NMAE +0,96 pp [+0,67; +1,31], NRMSE +1,27 pp [+0,81; +1,82].

**Horas com corte.**

602 dias, 10440 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] |
|---|---|---|
| P | 4,82 % [4,56; 5,14] | 6,39 % [6,01; 6,78] |
| A | 4,71 % [4,35; 5,14] | 6,29 % [5,74; 6,91] |
| EG | 4,68 % [4,45; 4,93] | 6,14 % [5,83; 6,44] |
| EGA | 4,65 % [4,35; 5,00] | 6,18 % [5,73; 6,66] |
| EGAp | 4,71 % [4,38; 5,13] | 6,27 % [5,73; 6,89] |
| ONS `val_previsao` | 6,31 % [5,81; 6,84] | 9,04 % [8,34; 9,79] |
| ONS `val_programado` | 3,24 % [3,07; 3,42] | 4,26 % [4,04; 4,51] |

Diferenças (pontos percentuais da capacidade, IC 95 %; negativo = o primeiro erra menos):

- EGA − A: NMAE -0,06 pp [-0,21; +0,09], NRMSE -0,11 pp [-0,37; +0,15].
- EGA − EG: NMAE -0,03 pp [-0,21; +0,18], NRMSE +0,04 pp [-0,24; +0,36].
- EGA − P: NMAE -0,17 pp [-0,37; +0,02], NRMSE -0,21 pp [-0,51; +0,09].
- EGA − ONS `val_previsao`: NMAE -1,66 pp [-2,03; -1,27], NRMSE -2,86 pp [-3,39; -2,32].
- EGA − ONS `val_programado`: NMAE +1,41 pp [+1,08; +1,77], NRMSE +1,92 pp [+1,42; +2,41].
- A − ONS `val_programado`: NMAE +1,47 pp [+1,11; +1,90], NRMSE +2,03 pp [+1,46; +2,69].

**Horas sem corte.**

461 dias, 4926 horas.

| previsão | NMAE % cap [IC 95 %] | NRMSE % cap [IC 95 %] |
|---|---|---|
| P | 5,64 % [5,33; 5,99] | 7,06 % [6,67; 7,47] |
| A | 4,30 % [4,05; 4,55] | 5,42 % [5,09; 5,81] |
| EG | 5,03 % [4,75; 5,33] | 6,33 % [5,97; 6,72] |
| EGA | 4,16 % [3,95; 4,37] | 5,25 % [4,97; 5,57] |
| EGAp | 4,24 % [4,02; 4,47] | 5,37 % [5,07; 5,70] |
| ONS `val_previsao` | 4,43 % [4,14; 4,69] | 5,69 % [5,29; 6,04] |
| ONS `val_programado` | 4,40 % [4,11; 4,66] | 5,67 % [5,26; 6,02] |

Diferenças (pontos percentuais da capacidade, IC 95 %; negativo = o primeiro erra menos):

- EGA − A: NMAE -0,14 pp [-0,33; +0,02], NRMSE -0,18 pp [-0,40; +0,02].
- EGA − EG: NMAE -0,87 pp [-1,11; -0,63], NRMSE -1,08 pp [-1,39; -0,79].
- EGA − P: NMAE -1,48 pp [-1,82; -1,17], NRMSE -1,81 pp [-2,22; -1,43].
- EGA − ONS `val_previsao`: NMAE -0,27 pp [-0,54; -0,01], NRMSE -0,44 pp [-0,80; -0,09].
- EGA − ONS `val_programado`: NMAE -0,24 pp [-0,50; +0,03], NRMSE -0,42 pp [-0,77; -0,06].
- A − ONS `val_programado`: NMAE -0,11 pp [-0,37; +0,19], NRMSE -0,24 pp [-0,60; +0,14].

## Desvio do pré-registro

Escrito em 2026-10-24, **antes** de qualquer número do portão. A seção "## Pré-registro" não muda (sha256 `2bda6bfbee98…`). Nenhum método, métrica, braço ou item do portão muda.

1. **Igualdade do EG com NaN dos dois lados.** A primeira execução de `--stage describe` (14:20–14:28 BRT) parou na igualdade, como o registro manda, antes de calcular EGA e EGAp: P e A reproduziram bit a bit (17 622 linhas, |Δ| 0), e o EG acusou 48 linhas "faltantes" e grade densa com |Δ| NaN. As 48 linhas são as 24 horas de 2024-10-01 e de 2024-10-02, o aquecimento do calibrador de produção, em que `conf_lo`, `conf_hi` e a grade densa são NaN **nos dois lados** (o `arm_EG.parquet` da H90a tem esses mesmos 48 NaN de intervalo e 240 linhas de grade com NaN); a função de igualdade contava NaN contra NaN como diferença. Corrigido: NaN dos dois lados conta como igual, NaN de um lado só conta como diferença infinita, e linha faltante passa a ser a que só existe de um lado (indicador do `merge`); teste com os dois casos, verde. Essas linhas ficam fora da janela pontuada (2025-01-01 em diante).

## Conferências do resultado (2026-10-24, depois do número)

Não mudam o método nem o portão.

1. **Execuções.** A primeira (14:20–14:28 BRT) parou na igualdade (desvio 1); a segunda (14:30–14:36) passou nas três igualdades e parou num defeito de código no alinhamento das linhas (máscara de linhas somente leitura no pandas), antes de qualquer pontuação; corrigido com teste de alinhamento e um teste de pontuação de ponta a ponta no mundo sintético (a378724). A terceira (14:43–14:53) produziu os números; a quarta (14:53–15:03) repetiu tudo e gravou quantis crus **idênticos** aos da terceira nos cinco braços (|Δ| 0) e o mesmo texto de resultado. A seção acima foi regravada a partir do `gate.json` da quarta só para acertar a linha do determinismo (formato da carga média); nenhum número mudou.
2. **Leitura.** A e EG repetem exatamente os números registrados pela H50 (+11,35 % [+6,12; +15,47]) e pela H90a (+5,18 % [+2,91; +7,51]). Com os 9 índices no modelo, as 17 colunas do ensemble do próprio dia não acrescentam ganho com IC > 0 (EGA contra A +0,80 %, contra o placebo +0,66 %), e o placebo, que só carrega o nível do mês do ensemble, fica igual a A (+0,14 %). Os dois caminhos corrigem em grande parte o mesmo erro, a representatividade dos 3 sítios de produção; a importância das `mos_*` no último ajuste (38,7 %) não se traduz em ganho fora da amostra. Nas horas sem corte EGA fica 0,24 pp abaixo do `val_programado` do ONS, com IC que toca 0 (A da H50: −0,11 pp, IC também com 0).
