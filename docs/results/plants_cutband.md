# Faixa das usinas condicionada ao risco de corte previsto (H74, sombra `plants_cutband`)

## Pré-registro

Escrito em 2026-10-21 **antes** de qualquer código desta variante. Nenhuma banda, cobertura, interval score, CRPS ou largura de `plants_cutband` foi calculada antes do congelamento do texto desta seção, nem a cobertura por tercil do P(corte). Até onde o repositório registra, ninguém calculou essa cobertura: H71 recortou pelo corte **realizado**, H73 pelo nível de sol e de vento e H20 pela hora do corte de ontem. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo (`scripts/shadow.py scoreboard`), com n ≥ 90 dias de emissão por usina. Este documento entra num commit **sozinho** (item 7), antes do código.

### Origem da hipótese, e o que ela já viu

A ideia nasceu de quatro leituras feitas no **mesmo período de desenvolvimento** (emissões de 2025-01-01 a 2026-10-12). Esse período contém o recorte do portão abaixo (2026-01-01..2026-10-12):

- **H71** (`cacimbas_cut_calibration.md`, diagnóstico sem veredito): sem corte na hora-alvo, a faixa de 80 % da Cacimbas segura a cobertura. Com corte do ONS > 1 % da capacidade, a cobertura cai a 0,53 (00–05 h) e a 0,64 (18–23 h), em células com n ≈ 230–260, e o y fica abaixo da q50 (P(y ≤ q50) de 0,58 a 0,86). A Malhadinha mostra o mesmo sinal. O estado de corte ali é o **realizado**, que não se conhece na emissão. O próprio doc pede, em "Se virar hipótese", um corte conhecido na emissão e a Malhadinha como controle, e diz que os números dele não escolhem bloco, limiar nem desfecho.
- **H73** (`cacimbas_cut_drivers.md`, diagnóstico sem veredito): o vento NWP da véspera vai junto com o corte horário (T3/T1 = 1,46 [1,31; 1,66] na Cacimbas e 1,43 [1,26; 1,64] na Malhadinha), e o sol NWP, com a estação controlada, não vai.
- **H18** (`curtailment_risk.md`, `src/models/curtailment_risk.py`): o produto P(corte) D+1 por usina já existe e é emitido às 13h em `data/forecasts/curtailment/D+1_<D>.json` (campos `probability`, `level`, `source` = "modelo" ou "climatologia"). As features dele (`FEATURES`) já incluem o vento NWP que a H73 apontou: `wind_mean` e `wind_max` são a média e o máximo diários de `nwp_wind_speed_100m_<usina>` nas linhas D+1 da própria previsão da usina emitida em D. `gen_cf` é a soma da q50 sobre capacidade × 24. A elas se somam o estado do corte em D−lag e o calendário. Nada novo é acrescentado ao P(corte).
- **H20** (`curtailment_tournament.md`, leitura 1): o classificador de corte discrimina bem, mas **subestima** a probabilidade quando o corte cresce no tempo (média 0,29 contra 0,34 observado na Cacimbas e 0,22 contra 0,32 na Malhadinha, em 2025-26), porque o treino vê um passado com menos corte. Por isso, abaixo, o P(corte) entra só pela **posição relativa** (tercis móveis), não pelo nível.

Consequências, declaradas antes: (i) a hipótese foi gerada vendo dados que incluem o recorte do portão. O portão é **necessário, nunca suficiente**, e só decide a entrada na família de Holm. (ii) A escolha de "bloco de 6 h" vem da H71, que a usou para descrever. Ela não foi otimizada, mas também não é independente daquele retrato. (iii) O `source` do P(corte) de cada usina ("modelo") foi decidido pelo BSS do próprio backtest de 2025-26 (`scripts/curtailment_risk.py --stage evaluate`, `use_model = lo > 0`). É uma escolha olhada no mesmo período: ela vale para o tipo de fonte, não para os valores, que são walk-forward. (iv) O veredito vem **somente** do prospectivo.

### Hipótese

Nas duas usinas eólicas, trocar só o **agrupamento** do calibrador de produção (de hora-alvo para bloco de 6 h-alvo × tercil do P(corte) conhecido na emissão) leva a faixa de 80 % entregue a ter **interval score (α = 0,2) menor** que o da produção e que o de `plants_cqr`, com a cobertura em 0,80 ± 0,03 e sem piora significativa do CRPS completo. O mecanismo esperado: nos dias de risco alto o grupo junta os resíduos negativos dos dias de corte e alarga a cauda de baixo; nos de risco baixo, estreita.

### Séries

`cacimbas` (prioridade) e `malhadinha` (controle), as usinas eólicas de `config/plants.toml`, alvo D+1 00 a 23 h, emissão em D. A Malhadinha **nunca pode piorar** (regras abaixo).

### O P(corte) usado (diário, conhecido na emissão)

O P(corte) da H18 é **diário**: é a probabilidade de o corte de D+1 passar de 5 % da energia potencial do dia (`THRESHOLD_FRAC = 0,05`). Ele **não** diz em que horas. A mesma probabilidade vale para as 24 horas-alvo de D+1 da usina. É um risco declarado: se o P diário não separar as horas de corte da noite (00–05 h e 18–23 h, onde a H71 viu a queda), a variante não ganha nada.

- **Prospectivo:** `probability` da usina em `data/forecasts/curtailment/D+1_<D>.json`, como gravado (write-once), qualquer que seja o `source`. A sombra roda no mesmo ciclo diário, **depois** da emissão do P(corte) e antes da primeira hora-alvo. Sem o JSON de D, ou sem a usina nele, não há emissão da sombra naquele dia. Nunca se preenche depois.
- **Histórico (semente e portão):** o P(corte) walk-forward point-in-time do backtest da H18 (`scripts/curtailment_risk.py`, `run_backtest` → `curtailment_risk.walk_forward`, refit mensal com os rótulos publicados até o início do mês menos `lag_days`, features de `data/processed/operational_d1_preds_plant_<id>_b.parquet`, gravado em `data/processed/curtailment_risk_backtest.parquet`). A coluna é `p_logit`, a do modelo emitido, para a usina cujo veredito é `use_model = true`, e `p_clim` se fosse `false`. Hoje as duas são "modelo". **Nunca o rótulo nem o corte realizado.** Dias de emissão a partir de 2026-10-13 usam o JSON, que existe desde então. A semente é point-in-time, mas não é idêntica ao vivo: o vivo reajusta o logit a cada emissão e o backtest, a cada mês. Essa diferença é declarada aqui e não é corrigida.

### A variante (fixada aqui; mudar qualquer item é outro nome e outro registro)

Nome `plants_cutband` (`config/shadow.toml`, `scope = "plants"`, `techs = ["eol"]`, `primary = "interval_score"`, `start = "2026-10-26"`).

1. **Igual à produção**, como em `plants_cqr` (H49): o mesmo snapshot de insumos, o mesmo modelo cru, o mesmo viés recente de 14 dias, a mesma mistura com o conjunto, o mesmo desconto das paradas programadas (`config/outages.toml`) e o **mesmo q50 entregue**. A variante recebe o que a produção entrega ao calibrador. O calibrador das usinas reconstrói a faixa a partir da q50 (resíduos da mediana), então a mudança é só no agrupamento, nunca nos quantis crus.
2. **Calibrador** = o de produção (`MondrianMedian` com ACI, `mondrian_median_aci`: miscoverage 0,2, γ = 0,005, a mesma regra de postos e a mesma regra `lo = min(lo, q50)`, `hi = max(hi, q50)`, `lo ≥ 0`). A única mudança é a chave do grupo: em vez da hora-alvo (24 grupos), **grupo = (bloco, classe)**, com bloco = `hora // 6` (0–5, 6–11, 12–17, 18–23) e classe ∈ {T1, T2, T3} = o tercil do P(corte) da usina no dia de emissão: **12 grupos por usina**. A ACI corre por grupo.
3. **Tercis móveis**, para mitigar a deriva da H20. Os cortes do dia D são `c1(D)` e `c2(D)`, os quantis 1/3 e 2/3 (interpolação linear do `numpy`) do P(corte) da mesma usina nos dias de emissão D−60..D−1 que têm P(corte), exigidos pelo menos 30 valores. A classe do dia é T1 se P < c1, T2 se c1 ≤ P < c2 e T3 se P ≥ c2. Cada linha do histórico guarda a classe do **seu** dia, calculada com os cortes do **seu** dia, de forma point-in-time e em fluxo. Não há reclassificação retroativa. Com menos de 30 valores na janela, não há emissão naquele dia.
4. **Janela = 120 resíduos por grupo**, fixada a priori e não ajustada. Um grupo recebe em média 6 horas × 1/3 dos dias, ou seja, 2 resíduos por dia, e 120 resíduos cobrem em média os mesmos ~60 dias da janela de produção (60 por hora). Um grupo com menos de 30 resíduos no dia impede a emissão daquele dia, sem cair para a produção.
5. **Histórico de calibração** como na H49: a semente do backtest mais os logs de produção já emitidos (q10 e q90 brutos, q50 sem desconto, horas de parada programada fora), recalibrados com este agrupamento. Nos dias em que a sombra tem log próprio, o log dela manda.
6. **Saída:** recorte em [0, capacidade] e desconto das paradas, como na produção. Log write-once em `data/forecasts/shadow/plants_cutband/` com `issued_at`, o P(corte) usado, `c1`, `c2`, a classe e o `source` do P(corte). Falha da sombra nunca afeta a produção.

### Braços do portão e da descrição

**P** = produção (`mondrian_median_aci` por hora). **Q** = `plants_cqr` (H49, `MondrianCQR(60, miscoverage = 0,2)`, sem ACI). **V** = `plants_cutband`. Dois braços só descritivos: **V0** = o mesmo calibrador agrupado só por bloco (4 grupos, janela 360, os mesmos ~60 dias). V0 separa o efeito de trocar hora por bloco do efeito do P(corte). **Vp** = placebo, V com as classes embaralhadas entre os dias de emissão dentro de cada mês-calendário, com semente 0. Ele mantém a proporção de dias por classe e destrói a ligação com o risco.

### Métricas

- **Primária:** interval score (Winkler) de α = 0,2 da faixa **entregue** (q10 e q90 gravados), `evaluation.probabilistic.interval_score`, por hora, em fração da capacidade da usina, médio por dia de emissão, só nas horas sem parada programada, como na H49.
- **Secundárias (descrevem; nenhuma decide sozinha):** cobertura do intervalo de 80 % por estado de corte **realizado** na hora-alvo (a definição da H71: corte do ONS > 1 % da capacidade) × bloco de 6 h. Ela é lida só depois, para ver se a queda de 0,53 e 0,64 diminui, e nunca entra na classe. Também são secundárias: a cobertura por classe do P(corte) × bloco; o CRPS completo (99 níveis) na grade alinhada aos quantis próprios da variante, como na H49, com a janela do grupo da linha no lugar da janela da hora; a largura média; a cobertura geral e por trimestre; P(y ≤ q50), igual à produção por construção; e a confiabilidade do próprio P(corte) (média emitida contra a taxa observada em janelas de 30 dias), para seguir a deriva da H20.

### Portão de entrada na família de Holm (política do ledger, item 6)

As incumbentes equivalentes (o mesmo objeto, a faixa de 80 % das usinas) são **`plants_cqr`** (Q, na família desde a H49) e a **produção** (P). O recorte fora da seleção é o dos dias de emissão **2026-01-01..2026-10-12**: nenhum parâmetro de V é escolhido com dados, mas, como dito acima, a **ideia** viu esse recorte. O ano de 2025 é lido e só descreve. O portão é calculado por `scripts/experiments/plants_cutband.py --stage describe`, a criar depois do commit deste registro, só com caches locais, nas horas em que P, Q, V, V0 e Vp têm realizado e intervalo finito (as mesmas linhas nos cinco braços). O número de dias excluídos por falta de P(corte) é reportado.

**G74**, por usina. Vale se, ao mesmo tempo:

1. o ganho relativo do interval score médio de V, 1 − IS_V / IS_ref, tem IC 95 % de bloco móvel de 7 dias (a reamostragem de `models.d1.block_bootstrap_skill`) com **limite inferior > 0 contra P e contra Q**;
2. o RMSE do q50 não piora contra P. Como só o calibrador muda, o q50 de V é idêntico ao de P por construção: qualquer diferença é defeito, para o estudo e não é lida como resultado;
3. V ganha do placebo Vp em interval score (estimativa pontual > 0). Se o placebo dá o mesmo ganho, o efeito é do reagrupamento, e não do risco previsto;
4. **Malhadinha, controle:** se o ganho de V contra P na Malhadinha tiver estimativa pontual < 0, a célula da Malhadinha não entra. Se a piora tiver IC 95 % com limite superior < 0, **nenhuma** das duas células entra.

Se G74 vale nas duas usinas, `plants_cutband` é declarada em `config/shadow.toml` com duas células na família de promoção, que passa de **m = 11 para m = 13**. Se vale só na Cacimbas, m = 12 (uma célula). Se não vale em nenhuma, a variante fica **descritiva** (`family = false`), m continua 11, e o rótulo máximo é "candidata a sombra". A família de produto da noite (H68) e a descritiva não mudam. O resultado de G74 é gravado na seção "Resultado", por commit, **antes** da declaração e antes de qualquer leitura do placar.

### Vazamento: testes exigidos antes de qualquer número

O código só pode produzir o portão depois de passarem estes testes, todos verificados primeiro em vermelho e depois em verde, no padrão de `test_predictions_ignore_everything_after_the_cutoff` e `test_a_hurdle_that_trains_past_the_cutoff_is_caught` (`tests/scripts/test_curtailment_tournament.py`) e de `test_features_ignore_everything_after_the_publication_cutoff` (`tests/models/test_curtailment_risk.py`):

1. **Envenenamento.** Corromper toda geração, todo corte do ONS e todo rótulo diário posteriores a D−lag 23:00 do primeiro dia de um mês do recorte deve deixar o P(corte) da semente, os cortes `c1` e `c2`, a classe e a faixa de V de todos os dias de emissão até esse dia **idênticos** (tolerância zero). Envenenar seis dias antes deve mudá-los, para provar que o teste não é vazio.
2. **Controle vermelho permanente.** Uma versão que classifica o dia pelo rótulo realizado de D+1 (ou pelo corte realizado) no lugar do P(corte) tem de ser apanhada pelo teste 1.
3. **Cortes só do passado.** Mudar o P(corte) de D, D+1 ou de qualquer dia posterior não muda `c1(D)` nem `c2(D)`.
4. **Produção intacta e replay.** A produção é bit a bit igual com e sem a sombra, o replay de um log da sombra é exato, e o P(corte) prospectivo lido é o do JSON gravado.

### Comparação PRIMÁRIA (prospectiva, a única com poder de veredito)

Placar `scripts/shadow.py scoreboard`, dias de emissão **a partir de 2026-10-26** (segunda-feira; nunca antes), gravados antes da primeira hora-alvo, com as 24 horas-alvo publicadas e dias em que produção e variante têm emissão. Dias sem emissão da sombra não entram e **nunca são preenchidos**. Replay e backfill reproduzem o log, mas não acrescentam dias. Só se a variante tiver célula (G74):

- **H74-C** (Cacimbas) e **H74-M** (Malhadinha): V contra a produção, interval score de α = 0,2 diário. Teste: Diebold-Mariano com variância HAC (lag de 6 dias) e correção HLN (h = 1), `evaluation.significance.dm_test_by_day`. **Holm** sobre a família de promoção inteira na data da leitura (com as células declaradas hoje, m = 13 se as duas entrarem).
- **Fora do Holm, como condição adicional (só restringe):** V contra `plants_cqr` (diferença média de interval score e ganho com IC 95 % de bloco de 7 dias), calculada na leitura, sem célula `versus`.

**Critério de aceitação**, por usina, mecânico, na leitura, n ≥ 90 dias de emissão, todos ao mesmo tempo:

1. diferença média de interval score de V contra a produção < 0 e p de Holm < 0,05;
2. contra `plants_cqr`: diferença média < 0 e ganho com IC 95 % de bloco de 7 dias que exclui 0;
3. cobertura do intervalo de 80 % em 0,80 ± 0,03;
4. CRPS completo, na grade própria, não pior com significância que o da produção (DM-HLN unilateral sem ajuste, p < 0,05, reprova);
5. na Malhadinha, nenhuma piora: diferença média de interval score contra a produção ≤ 0.

Rótulos: 1 a 5 → **candidata a promoção** (nada vira produção por este estudo; mudar o calibrador servido é decisão do Tier 1 e exige o gate de produção). 1 vale e 2 não → **`plants_cqr` basta**. Interval score significativamente pior que o da produção (diferença > 0, p de Holm < 0,05) → **rejeitada**. Parada pelas regras de abandono → **abandonada**. O resto → **inconclusiva**. Sem célula (G74 não valeu), os itens 1 a 5 são lidos como descrição, e o máximo é "candidata a sombra". Com n < 90, nada promove.

**Data da leitura:** com a primeira emissão em 2026-10-26, o 90º dia de emissão é 2027-01-23, e os alvos de D+1 saem do ONS com atraso. A **leitura é em 2027-01-25**, uma vez, e desliza um dia a cada dia sem emissão válida, por usina. Ler antes não dá veredito.

### Critérios de abandono (leitura semanal, só para parar a emissão; não são veredito de promoção)

A sombra passa a `status = "retired"` (os logs ficam) se, em qualquer leitura:

1. **dados:** mais de 15 % dos dias dos últimos 30 sem emissão válida (sem JSON do P(corte), cortes com menos de 30 valores ou grupo com menos de 30 resíduos contam), com pelo menos 30 dias de janela;
2. **cobertura:** com pelo menos 60 dias de emissão, cobertura do intervalo de 80 % fora de 0,80 ± 0,06 em qualquer usina;
3. **acurácia:** com pelo menos 60 dias, skill de interval score de V sobre a produção ≤ −3 % com limite superior do IC 95 % de bloco de 7 dias < 0, em qualquer usina;
4. **Malhadinha:** com pelo menos 60 dias, skill de interval score sobre a produção < 0 com limite superior do IC < 0 na Malhadinha. A célula dela para, mesmo que a Cacimbas continue;
5. **P(corte) mudado ou vazio:** `source` = "climatologia" em mais de metade dos últimos 30 dias de uma usina (o tercil vira calendário, não risco), ou mudança de `THRESHOLD_FRAC`, de `FEATURES` ou da regra de emissão da H18;
6. **suplantada ou quebrada:** o calibrador de produção das usinas muda, a receita dos itens 1 a 6 muda, ou o artefato fica sem refit além do limite de idade (`check_model_age` recusa) e o refit não é recuperado em 5 dias.

Parar não muda o que já foi emitido: a leitura final usa os dias emitidos, e com n < 90 nada promove.

### O que NÃO conta como evidência

- **Qualquer métrica de 2025-01-01..2026-10-12**, inclusive os números da H71, da H73, da H20 e do portão G74: servem ao portão e à descrição, e não dão veredito.
- A semente e qualquer faixa de dia anterior ao `start`, por replay ou backfill.
- Leituras com n < 90, leituras semanais (só servem às regras de abandono) e qualquer p-valor delas.
- A cobertura por estado de corte realizado, por bloco, por classe ou por mês: descreve, não decide, e não é corrigida por Holm.
- Ganho sobre a produção sem ganho sobre `plants_cqr` (rótulo "basta", não "candidata").
- Qualquer variante derivada depois de ver resultado (outro número de classes, outro bloco, outra janela de tercis ou de resíduos, outro limiar do P(corte), o P(corte) em nível no lugar do tercil, ACI desligada, o CQR com o mesmo agrupamento): é outro nome e outro registro.

### O que esta sombra nunca faz

Não muda a emissão de produção, nem a faixa servida, nem o P(corte) da H18. Não aparece no site, no digest semanal (`scripts/weekly_digest.py`, salvo a aplicação mecânica destas regras de abandono) nem em produto nenhum antes do veredito. Não reajusta nada depois de ver resultado: se o desenho falhar, vira outro nome e outro registro. Não muda `config/eval_protocol.toml`.

### Fora do escopo

Condicionar os quantis crus ou o q50 ao risco de corte; um P(corte) horário (que seria hipótese própria); acrescentar features ao P(corte); a solar e o NE agregado; a reemissão da noite (H68).

### Como rodar (a criar depois do commit deste registro)

```
PYTHONPATH=src:scripts python scripts/curtailment_risk.py --stage evaluate
PYTHONPATH=src:scripts python scripts/experiments/plants_cutband.py --stage describe
PYTHONPATH=src:scripts python scripts/shadow.py scoreboard
```

## Resultado

Gerado por `scripts/experiments/plants_cutband.py --stage describe` em 2026-10-21, só com caches locais. Período de **desenvolvimento** (dias de emissão 2026-01-01..2026-10-12): estes números decidem só a entrada na família de Holm (portão G74), **não têm poder de veredito** e não promovem nada.

Insumos: a semente do backtest das usinas (`data/operational/plants/calib_seed_<id>.parquet`, os quantis crus fora da amostra que a produção calibra) com a geração realizada, e o P(corte) walk-forward point-in-time da H18 (`data/processed/curtailment_risk_backtest.parquet`, `p_logit`, as duas usinas com `use_model = true`), o mesmo da semente da sombra (`--stage seed`). O backtest da H18 não foi refeito: é o gravado em 2026-10-13 pelo mesmo código (`scripts/curtailment_risk.py --stage evaluate`). Os quatro testes de vazamento e de igualdade do pré-registro (`tests/scripts/test_plants_cutband.py`) passaram antes deste número.

Braços: **P** produção (`mondrian_median_aci` por hora), **Q** `plants_cqr`, **V** `plants_cutband` (12 grupos bloco × tercil, janela 120), **V0** só bloco (janela 360), **Vp** placebo (classes embaralhadas dentro do mês, semente 0). Mesmas horas nos cinco braços (realizado e intervalo finito em todos). Interval score α = 0,2 em fração da capacidade, médio por dia de emissão; ganho = 1 − IS_V / IS_ref com IC 95 % de bloco móvel de 7 dias.

### Portão G74

| usina | dias | horas | IS P | IS Q | IS V | IS V0 | IS Vp | ganho V vs P | ganho V vs Q | ganho V vs Vp | RMSE q50 P / V (MW) | G74 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Cacimbas | 281 | 6654 | 0.6424 | 0.6397 | 0.6480 | 0.6398 | 0.6518 | -0.87 % [-2.44; +1.16] | -1.29 % [-3.89; +1.56] | +0.58 % [-1.35; +2.97] | 16.256 / 16.256 | não vale |
| Malhadinha | 281 | 6654 | 0.6472 | 0.6357 | 0.6577 | 0.6441 | 0.6612 | -1.62 % [-3.27; +0.53] | -3.45 % [-5.40; -1.02] | +0.53 % [-1.04; +2.60] | 4.433 / 4.433 | não vale |

Itens do portão por usina (1: IC > 0 contra P e contra Q; 2: q50 idêntico; 3: ganho pontual sobre o placebo):

- Cacimbas: 1 contra P não, 1 contra Q não, 2 sim, 3 sim. Dias do recorte: 282; sem P(corte): 1 (2026-10-12); sem emissão de algum braço (P(corte), tercil ou grupo < 30): 1.
- Malhadinha: 1 contra P não, 1 contra Q não, 2 sim, 3 sim. Dias do recorte: 282; sem P(corte): 1 (2026-10-12); sem emissão de algum braço (P(corte), tercil ou grupo < 30): 1.
- Controle (item 4): ganho de V contra P na Malhadinha -1.62 % [-3.27; +0.53].

**Resultado de G74:** células que entram = nenhuma. Não vale em nenhuma usina: a variante fica **descritiva** (`family = false`), m continua 11 e o rótulo máximo é "candidata a sombra".

Descritivo do V0 e do placebo contra P (não decidem): Cacimbas V0 +0.40 % [-0.51; +1.26], Vp -1.45 % [-3.15; +0.22], Q +0.42 % [-2.31; +3.09]; Malhadinha V0 +0.47 % [-0.42; +1.37], Vp -2.16 % [-3.95; -0.52], Q +1.77 % [-0.35; +3.91].

<!-- G74 {"cells": [], "family": false} -->

### Secundárias (descrevem; nenhuma decide)

| usina | cobertura P / Q / V / V0 / Vp | largura/cap P / Q / V | CRPS/cap P / Q / V (grade própria de Q e V) | P(y ≤ q50) |
|---|---|---|---|---|
| Cacimbas | 0.808 / 0.808 / 0.803 / 0.805 / 0.803 | 0.477 / 0.522 / 0.477 | 0.1045 / 0.1052 / 0.1049 | 0.511 |
| Malhadinha | 0.828 / 0.829 / 0.816 / 0.812 / 0.817 | 0.499 / 0.545 / 0.493 | 0.1059 / 0.1062 / 0.1070 | 0.504 |

Cobertura do intervalo de 80 % por classe do P(corte) × bloco de 6 h (P / V; n horas):

| usina | classe | 00–05 | 06–11 | 12–17 | 18–23 |
|---|---|---|---|---|---|
| Cacimbas | T1 | 0.79 / 0.81 (n 564) | 0.82 / 0.79 (n 564) | 0.78 / 0.80 (n 564) | 0.83 / 0.82 (n 564) |
| Cacimbas | T2 | 0.84 / 0.81 (n 558) | 0.81 / 0.81 (n 555) | 0.79 / 0.81 (n 546) | 0.82 / 0.79 (n 546) |
| Cacimbas | T3 | 0.78 / 0.80 (n 561) | 0.80 / 0.80 (n 552) | 0.84 / 0.80 (n 540) | 0.78 / 0.80 (n 540) |
| Malhadinha | T1 | 0.85 / 0.82 (n 594) | 0.80 / 0.80 (n 594) | 0.78 / 0.81 (n 594) | 0.82 / 0.83 (n 594) |
| Malhadinha | T2 | 0.85 / 0.84 (n 516) | 0.81 / 0.83 (n 513) | 0.81 / 0.83 (n 510) | 0.85 / 0.82 (n 507) |
| Malhadinha | T3 | 0.86 / 0.82 (n 573) | 0.82 / 0.79 (n 564) | 0.86 / 0.79 (n 546) | 0.82 / 0.82 (n 549) |

Cobertura por estado de corte **realizado** na hora-alvo (H71: corte do ONS > 1 % da capacidade) × bloco (P / Q / V; n horas). Lida só depois; nunca entra na classe:

| usina | corte | 00–05 | 06–11 | 12–17 | 18–23 |
|---|---|---|---|---|---|
| Cacimbas | sem | 0.82 / 0.81 / 0.82 (n 1634) | 0.78 / 0.78 / 0.78 (n 618) | 0.76 / 0.76 / 0.77 (n 671) | 0.82 / 0.81 / 0.81 (n 1587) |
| Cacimbas | com | 0.35 / 0.20 / 0.53 (n 49) | 0.83 / 0.86 / 0.81 (n 1053) | 0.84 / 0.84 / 0.82 (n 979) | 0.59 / 0.46 / 0.59 (n 63) |
| Malhadinha | sem | 0.87 / 0.85 / 0.83 (n 1635) | 0.83 / 0.85 / 0.82 (n 717) | 0.78 / 0.78 / 0.77 (n 769) | 0.84 / 0.84 / 0.83 (n 1587) |
| Malhadinha | com | 0.44 / 0.38 / 0.65 (n 48) | 0.80 / 0.83 / 0.79 (n 954) | 0.85 / 0.85 / 0.84 (n 881) | 0.59 / 0.60 / 0.63 (n 63) |

Cobertura por trimestre (P / Q / V):

- Cacimbas: T1 0.805 / 0.794 / 0.796; T2 0.767 / 0.805 / 0.772; T3 0.844 / 0.829 / 0.833; T4 0.848 / 0.769 / 0.852
- Malhadinha: T1 0.824 / 0.834 / 0.801; T2 0.808 / 0.808 / 0.817; T3 0.846 / 0.838 / 0.826; T4 0.875 / 0.886 / 0.837

Confiabilidade do próprio P(corte) no recorte (média emitida contra taxa observada, janelas de 30 dias):

- Cacimbas: 0.52 vs 0.47 (n 30); 0.29 vs 0.27 (n 30); 0.36 vs 0.73 (n 30); 0.64 vs 0.87 (n 30); 0.65 vs 0.67 (n 30); 0.65 vs 0.60 (n 30); 0.69 vs 0.73 (n 30); 0.67 vs 0.67 (n 30); 0.65 vs 0.73 (n 30); 0.70 vs 0.86 (n 14)
- Malhadinha: 0.44 vs 0.40 (n 30); 0.23 vs 0.30 (n 30); 0.37 vs 0.53 (n 30); 0.71 vs 0.83 (n 30); 0.67 vs 0.70 (n 30); 0.65 vs 0.57 (n 30); 0.79 vs 0.80 (n 30); 0.71 vs 0.63 (n 30); 0.67 vs 0.70 (n 30); 0.72 vs 0.93 (n 14)
