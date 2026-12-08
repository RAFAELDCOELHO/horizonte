# Eólica do NE com o IFS ENS e o plano de corte do ONS juntos (H82)

## Pré-registro

Escrito em 2026-10-22 **antes** de qualquer código de estudo e de qualquer número desta hipótese. Nenhum modelo foi ajustado com as 16 colunas juntas, e nenhum CRPS, RMSE, cobertura ou ganho de EV ou de EVp (definidos abaixo) foi calculado. Os únicos números vistos são os das H76a e H81a, que usaram cada fonte **sozinha** (declarados em "Origem da hipótese, e o que ela já viu"). Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo (`scripts/shadow.py scoreboard`), com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** (item 7), antes do código.

O estudo tem duas partes, registradas juntas: **H82a**, retrospectiva e de desenvolvimento, que só decide se a combinação vira sombra; e **H82b**, prospectiva, a única com poder de veredito.

### Origem da hipótese, e o que ela já viu

A diretiva do projeto é o melhor modelo de aprendizado possível. Dois sinais passaram no portão de desenvolvimento, e só na eólica agregada do NE (`ne_eol`):

- **H76** (`ne_ifs_ens.md`): a distribuição do vento a 100 m do IFS ENS da dynamical.org (12 colunas: média, p10, p90 e desvio-padrão dos 51 membros em Fortaleza, Mossoró e Caetité) somada à receita de produção. Braço E da H76a: CRPS completo **+2,04 % [+0,52; +3,71]** contra a produção, RMSE do q50 +3,04 % [+1,41; +4,79]; 2025 +2,47 %, 2026 +1,44 % [−0,68; +3,85]. A sombra `ne_ens` está declarada (descritiva, `family = false`), com início em 2026-10-23.
- **H81** (`plan_cut_state.md`): 4 colunas do plano de corte do ONS para o dia D (`programacao_x_previsao` de D) somadas à receita de produção. Braço V da H81a na NE eólica: CRPS completo **+2,57 % [+1,38; +3,76]**, RMSE do q50 +3,96 % [+2,59; +5,46]; 2025 +3,01 %, 2026 +1,95 %; contra o placebo Vp +1,70 % [+0,45; +2,84]; o item 6 da política vale (`family = true`). A sombra `plan_cut_state` espera a paridade entre o consolidado e a cópia ao vivo com 30 dias (cerca de 2026-11-17).

O que a H82 tem de diferente: as duas fontes carregam informação de natureza distinta. O IFS ENS é meteorologia probabilística (o que o vento fará e quão incerto está); o plano do ONS é a decisão do operador sobre o corte (o quanto do vento será retido). Nenhum dos dois estudos viu a outra fonte, e **nenhum modelo com as duas foi ajustado**. O que não foi visto: se o ganho soma, se uma fonte absorve a outra (parte do ganho de V vem do nível mensal do plano, o que o placebo da H81 já mostrou: Vp sozinho deu RMSE +2,35 % [+1,27; +3,49]) ou se a combinação perde por excesso de colunas num conjunto de treino de cerca de dois anos.

Consequências, declaradas antes:

- **Reuso do período.** As duas fontes já passaram, cada uma, no seu portão neste mesmo período de desenvolvimento (2025-01-01..2026-10-12), e o recorte de 2026 foi visto pelos dois portões. O portão G82 é **necessário, nunca suficiente**, e o veredito vem **somente** do prospectivo. Por isso o G82 exige vencer E e V, e não só a produção.
- **Paridade da H81.** A fonte do plano no prospectivo é a cópia ao vivo, e a diferença entre ela e o consolidado (que treina e pontua a H82a) está por medir. A H82b não começa antes de essa medida estar gravada (ver "H82b").

### Hipótese

Na eólica do NE, as duas fontes são informação complementar. Somadas na receita de produção, as 12 colunas do IFS ENS e as 4 do plano de corte do ONS reduzem o CRPS completo da D+1 mais do que cada fonte sozinha: o CRPS de EV é menor que o de P, o de E e o de V.

### Série

`ne_eol` (eólica agregada do NE, `ons_hourly`), alvo D+1 00 a 23 h, emissão em D 13:00 BRT. Tudo em UTC−3 (Fortaleza). Uma série, uma célula, um portão. A solar, as usinas e as demais séries ficam **fora** (ver "Fora do escopo").

### Dados e colunas

Reusa **exatamente**, sem reescrever, as fontes, os pontos, as horas e as colunas dos dois estudos; mudar qualquer item é outro nome e outro registro.

- **12 colunas do IFS ENS (H76).** Dataset `ecmwf-ifs-ens-forecast-15-day-0-25-degree` da dynamical.org, `wind_u_100m` e `wind_v_100m`; velocidade por membro (`sqrt(u² + v²)`), interpolação linear no tempo membro a membro entre os prazos de 27 a 51 h, nos pontos de grade mais próximos de Fortaleza, Mossoró e Caetité; por sítio `ens_mean_s`, `ens_p10_s`, `ens_p90_s` e `ens_sd_s` (quantis lineares, desvio-padrão com ddof = 0). Só a corrida das 00 UTC de D. Corrida ausente ou incompleta dá NaN nas colunas do dia, nunca outra corrida.
- **4 colunas do plano (H81).** `plan_ret_h`, `plan_sin_h`, `plan_sin_dia` e `plan_ser_dia`, com as definições, o mapeamento congelado `config/ons_ne_mapping.csv` (sha256 `0bfa84f8f48efc26f0015722ff9c81e3172858cd25087ba52b10bed83622c6f3`), o limiar de 1 % da capacidade e o alinhamento dos patamares da H81. O plano lido é o de `dat_programacao` = D, **nunca D+1**. Sem arquivo do plano de D, as 4 colunas ficam NaN e o dia é contado.
- **Histórico (H82a):** o da dynamical.org (`data/raw/ifs_ens/`) e o consolidado do plano (`data/raw/ons_programacao/xprev/`), como nas H76a e H81a.
- **Início do treino:** `NWP_TRAIN_START`, como na H76. O IFS ENS existe desde 2024-04-01 e o plano desde 2024-10-01; antes disso, as colunas da fonte respectiva são NaN (tratado nativamente pelo LightGBM).
- **Receita fora das 16 colunas:** a de produção da eólica do NE (`operational_d1.py`, modelo b multi-NWP), sem outra mudança: o mesmo quadro de features, `models.d1._PARAMS` **sem ajuste**, a grade de quantis, o refit mensal walk-forward, o calibrador `mondrian_median_aci` com o mesmo aquecimento e o recorte em [0, capacidade SIGA do dia de emissão].

### Braços

Todos com a receita de produção, o mesmo walk-forward mensal, `_PARAMS` sem ajuste e o calibrador de produção. Mesmas linhas em todos os braços (realizado, q50 e grade densa finitos em todos).

- **P** = produção, recalculada pelo mesmo código do estudo, que tem de reproduzir o cache `operational_d1_preds_eol_b_mnwp.parquet` bit a bit (|Δq50| máx. **0**; senão é defeito do estudo e o resultado não é lido).
- **E** = P + as 12 colunas do IFS ENS (o braço E da H76a).
- **V** = P + as 4 colunas do plano (o braço V da H81a na NE eólica).
- **EV** = P + as 16 colunas. É a variante da sombra.
- **EVp** (placebo) = EV com as 16 colunas permutadas entre os dias de emissão dentro de cada mês-calendário, semente 0, a **mesma** permutação para as 16 colunas e para as 24 horas do dia, no treino e na previsão (o mecanismo do placebo das H76 e H81: um gerador, meses em ordem, linhas inteiras do dia doador).

### H82a: retrospectiva (desenvolvimento, sem veredito)

#### Janela e métricas

Dias de emissão **2025-01-01..2026-10-12**, walk-forward com o refit mensal (nenhum ajuste vê o mês que pontua).

- **Primária:** ganho relativo do **CRPS completo** (99 níveis, distribuição alinhada, a definição do protocolo v3) de EV contra P, `1 − CRPS_EV / CRPS_P`, IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0; a mesma reamostragem das H75 a H81).
- **Secundárias:** o mesmo ganho de EV contra E e de EV contra V; o ganho relativo do RMSE do q50 de EV contra P (`models.d1.block_bootstrap_skill`, mesmo IC).
- **Descritivas (não decidem):** os ganhos de E, V e EV contra P lado a lado (para ver se somam); o ganho de EVp contra P; o RMSE do q50 de EV contra E e contra V; os ganhos por ano; cobertura do intervalo de 80 %, largura média e P(y ≤ q50) por bloco de 6 h-alvo; o ganho de EV contra P por tercil de `ens_sd` (média dos três sítios no dia) e por tercil de `plan_sin_dia`; a importância (ganho) das 16 colunas no último ajuste; o número de dias sem corrida do IFS ENS e sem plano; o skill de EV contra a referência forte R (H57), se R da NE eólica estiver em cache (item 4 da política).

#### Portão G82 (vira sombra?)

Calculado por `scripts/experiments/ne_wind_combo.py --stage describe`, a criar depois do commit deste registro. Vale se, ao mesmo tempo:

1. **CRPS completo contra a produção:** ganho de EV contra P ≥ **2 %** (estimativa pontual) **e** IC 95 % de bloco de 7 dias com limite inferior > 0;
2. **Contra cada fonte sozinha:** ganho de CRPS completo de EV contra E **e** de EV contra V, ambos com IC 95 % de bloco de 7 dias com limite inferior > 0 (se um dos dois falha, a combinação não se justifica e basta a melhor fonte isolada: nada é declarado);
3. **RMSE do q50:** ganho de EV contra P com IC 95 % de bloco de 7 dias com limite inferior > 0;
4. **Estabilidade:** estimativa pontual do ganho de CRPS completo de EV contra P > 0 em 2025 e em 2026 separadamente;
5. **Placebo:** ganho de CRPS completo de EV sobre EVp com IC 95 % de bloco de 7 dias com limite inferior > 0;
6. **Cobertura:** cobertura do intervalo de 80 % de EV em 0,80 ± 0,03;
7. **Igualdade:** P reproduz o cache de produção bit a bit, e E e V reproduzem os braços já gravados das H76a e H81a (`data/processed/ne_ifs_ens/arm_E.parquet` e `data/processed/plan_cut_state/arm_ne_eol_V.parquet`; |Δq50| máx. **0** nas linhas em comum), como checagem de igualdade.

Se G82 vale, `ne_wind_combo` é declarada em `config/shadow.toml` (H82b), por commit à parte; se não vale, a hipótese fica **descritiva**, nada é emitido, e o rótulo máximo é "candidata a sombra" não exercida. O resultado de G82 é gravado na seção "Resultado", por commit, **antes** de qualquer declaração.

### Vazamento: testes exigidos antes de qualquer número

O código só pode produzir o portão depois de passarem estes testes, todos verificados primeiro em vermelho e depois em verde, no padrão de `test_predictions_ignore_everything_after_the_cutoff` (`tests/scripts/test_curtailment_tournament.py`). Valem, **para cada fonte**, os testes das duas hipóteses, mais os de junção:

1. **Corrida certa (H76).** Para cada dia de emissão D, as 12 colunas vêm só da corrida das 00 UTC de D e dos prazos 27 a 51 h; trocar os valores de qualquer outra corrida (inclusive a das 00 UTC de D+1) não muda nada.
2. **Membro a membro (H76).** Velocidade e interpolação por membro; uma versão que calcula a velocidade da média de u e v falha num teste com membros sintéticos.
3. **Plano certo (H81).** O arquivo lido tem `dat_programacao` = D em **todas** as linhas (conferido no conteúdo, e na cópia ao vivo pelo cabeçalho `source`); um arquivo cujo conteúdo não é de D vira NaN, nunca é aceito.
4. **Alinhamento e conta (H81).** Com um arquivo sintético, a coluna a da hora h de D+1 vem da hora h de D (patamares 2h+1 e 2h+2); a parte positiva é por ponto e por patamar; par com um lado ausente sai das duas somas; `Σprev` < 1 % da capacidade dá NaN.
5. **Envenenamento do futuro, tolerância zero, das duas fontes ao mesmo tempo.** Corromper o realizado, todo NWP (determinístico e ensemble) de corridas e horas posteriores ao corte de produção do primeiro dia de um mês do recorte e todo plano com `dat_programacao` ≥ D+1 (no histórico e na cópia ao vivo) deve deixar as 16 colunas e os quantis de EV de todos os dias de emissão até D **idênticos** (diferença zero). Envenenar a partir de D−2 a corrida do IFS ENS, e separadamente o plano de D, deve mudá-los, para provar que o teste não é vazio **em cada fonte**.
6. **Controle vermelho permanente, uma versão por fonte.** Uma versão que lê a corrida das 00 UTC de D+1 e outra que lê o plano de D+1 têm de ser apanhadas, cada uma, pelo teste 5.
7. **Junção.** As 16 colunas de EV são exatamente as 12 de E e as 4 de V, geradas pelo mesmo código das H76a e H81a (importado, não reescrito), sem colisão de nomes; a permutação de EVp é uma só para as 16 colunas e as 24 horas, no treino e na previsão (uma versão que permuta cada fonte à parte falha).
8. **Os modelos não veem o mês pontuado** e **a produção fica intacta:** o P do estudo é `operational_d1.walk_forward` bit a bit, e rodar o estudo não altera nenhum insumo da produção, nem o das H76 e H81.

### H82b: prospectiva (a única com poder de veredito)

Só existe se G82 valer. Nome `ne_wind_combo` (`config/shadow.toml`, `scope = "ne"`, `techs = ["eol"]`, `primary = "crps"`), receita = EV, com o mesmo refit mensal.

- **Dado ao vivo:** só as cópias ao vivo das duas fontes, nenhuma outra. IFS ENS: a corrida das 00 UTC de D completa na dynamical.org, lida no momento da emissão (a fonte da `ne_ens`, pela pontualidade medida no histórico do servidor); sem ela, **não há emissão** da sombra naquele dia, nunca se preenche depois e nunca se usa outra corrida. Plano: a cópia `data/ons_forecast/<D>.csv.xz` do dia D, gravada antes da emissão de D; sem ela, as 4 colunas ficam NaN naquele dia e o dia é contado (a regra da `plan_cut_state`), nunca se usa outro dia nem o plano de D+1. O treino usa os históricos da H82a (dynamical.org e consolidado do plano), o que é declarado.
- **Start:** o dia seguinte ao commit que declara a sombra. Ela **não começa antes das duas condições de start das fontes**: a da `ne_ens` (início em 2026-10-23) e a da `plan_cut_state` (a medida de paridade consolidado × cópia ao vivo com pelo menos 30 dias de sobreposição, gravada por commit; cópia ao vivo desde 2026-10-18, cerca de 2026-11-17). Também não antes de G82 estar gravado por commit.
- **Log:** write-once em `data/forecasts/shadow/ne_wind_combo/`, com `issued_at`, a corrida usada, a identificação do arquivo ao vivo do plano (dia da programação, `Last-Modified`, sha256) e as 16 colunas. Falha da sombra nunca afeta a produção.

### Família de Holm (política do ledger, item 6)

As incumbentes equivalentes são a **produção** da eólica do NE e as sombras de cada fonte: `ne_ens` (E) e `plan_cut_state` (V). `ne_wind_combo` só entra na família de promoção se EV vencer P, E **e** V no recorte 2026-01-01..2026-10-12 da H82a, com IC 95 % de bloco de 7 dias > 0 em CRPS completo **e** em RMSE do q50, nas três comparações (seis ICs). O recorte já foi visto pelos portões das H76a e H81a, e isso é declarado. Entrando, a família passa de **m = 11 para m = 12**, ou de 12 para 13 se a célula da NE eólica da `plan_cut_state` (H81, `family = true`) já estiver declarada na família; sem isso, a sombra fica **descritiva** (`family = false`) e m não muda.

### Comparação PRIMÁRIA

Placar `scripts/shadow.py scoreboard`, dias de emissão a partir do `start`, gravados antes da primeira hora-alvo, com as 24 horas-alvo publicadas e emissão nos dois braços. **H82-EV** (eólica do NE): EV contra a produção, CRPS completo diário. Teste: Diebold-Mariano com variância HAC (lag de 6 dias) e correção HLN (h = 1), `evaluation.significance.dm_test_by_day`, **Holm** sobre a família de promoção inteira na data da leitura.

**Critério de aceitação**, mecânico, n ≥ 90 dias de emissão, todos ao mesmo tempo:

1. diferença média de CRPS completo de EV contra a produção < 0 e p de Holm < 0,05;
2. ganho de RMSE do q50 com IC 95 % de bloco de 7 dias que exclui 0;
3. cobertura do intervalo de 80 % em 0,80 ± 0,03 e P(y ≤ q50) em 0,50 ± 0,05;
4. diferença média de CRPS completo de EV contra cada uma das sombras `ne_ens` e `plan_cut_state` < 0 (estimativa pontual, sem teste), nos dias de emissão em comum com cada uma.

Rótulos: 1 a 4 → **candidata a promoção** (nada vira produção por este estudo; mudar a receita servida é decisão do Tier 1 e exige o gate de produção). CRPS significativamente pior que a produção (diferença > 0, p de Holm < 0,05) → **rejeitada**. Parada pelas regras de abandono → **abandonada**. O resto → **inconclusiva**. Com n < 90, nada promove.

**Data da leitura:** o 90º dia de emissão válida mais 2 dias (atraso do ONS), uma vez; desliza um dia a cada dia sem emissão válida. Ler antes não dá veredito.

### Critérios de abandono (leitura semanal, só para parar a emissão; não são veredito)

A sombra passa a `status = "retired"` (os logs ficam) se, em qualquer leitura:

1. **dados:** mais de 15 % dos dias dos últimos 30 sem emissão válida (sem a corrida de D do IFS ENS na hora da emissão), ou mais de 15 % sem a cópia ao vivo do plano de D, com pelo menos 30 dias de janela;
2. **fonte:** qualquer das duas fontes muda o formato, a resolução, o número de membros, o nome ou a semântica (colunas, patamares, `dat_programacao`), deixa de servir o vento a 100 m, ou o arquivamento de `data/ons_forecast/` para;
3. **acurácia:** com pelo menos 60 dias, skill de CRPS completo de EV sobre a produção ≤ −3 % com limite superior do IC 95 % de bloco de 7 dias < 0;
4. **cobertura:** com pelo menos 60 dias, cobertura do intervalo de 80 % fora de 0,80 ± 0,06;
5. **suplantada ou quebrada:** a receita de produção da eólica do NE muda, a receita de EV ou a de qualquer das 16 colunas muda, ou o artefato fica sem refit além do limite de idade (`check_model_age` recusa) e o refit não é recuperado em 5 dias.

Parar não muda o que já foi emitido: a leitura final usa os dias emitidos, e com n < 90 nada promove.

### O que NÃO conta como evidência

- Qualquer métrica de 2025-01-01..2026-10-12, inclusive o portão G82, as medidas de paridade e os números das H76a e H81a.
- Qualquer dia anterior ao `start`, por replay ou backfill.
- Leituras com n < 90, leituras semanais e qualquer p-valor delas.
- O braço EVp, os recortes por ano, por bloco e por tercil, a comparação de aditividade e a importância das colunas: descrevem, não decidem.
- Qualquer variante derivada depois de ver resultado (só a média do ensemble, só parte das colunas de cada fonte, interações construídas à mão entre as fontes, outro placebo, outros prazos, outras usinas ou séries, o plano de D+1, o AIFS ENS, o GEFS): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda a emissão de produção, a receita, o calibrador nem a faixa servida da eólica do NE. Não altera as H76 e H81, as sombras `ne_ens` e `plan_cut_state`, os arquivos `data/ons_forecast/` e `data/nwp_ensembles/`, o mapeamento `config/ons_ne_mapping.csv` nem `config/eval_protocol.toml`. Não lê o plano de D+1 nem a corrida de D+1. Não aparece no site, no digest semanal (`scripts/weekly_digest.py`, salvo a aplicação mecânica destas regras de abandono), nos endpoints nem em produto nenhum antes do veredito. Não reajusta nada depois de ver resultado. Parâmetros livres escolhidos com dados: **0**.

### Fora do escopo

A solar do NE, as usinas, a combinação de outras fontes (AIFS ENS, GEFS, vento medido, carga, CMO), a dispersão no conformal (H51), a retenção em duas etapas (H78), o plano de D+1 (H68) e qualquer ajuste dos `_PARAMS` para as 16 colunas.

### Leituras que o registro deixa ao código

- A ordem e os nomes das 16 colunas: as de produção, depois as 12 do IFS ENS, depois as 4 do plano, sem colisão de nomes.
- Quais construtores das H76a e H81a são importados (`ne_ifs_ens.py`, `plan_cut_state.py`) e como se reproduz a mesma permutação em EVp (o mecanismo de `plants_obs_wind.placebo` ou o de `sol_twostage.placebo_days`; vale um só, com um gerador, semente 0, meses em ordem, as 16 colunas e as 24 horas juntas).
- A comparação de EV contra E e contra V: `night_blend.crps_block_skill` e `models.d1.block_bootstrap_skill` com E ou V no lugar de P como referência, a mesma reamostragem.
- As linhas em comum quando as linhas das H76a e H81a diferirem das do EV: a igualdade do item 7 do G82 é sobre as linhas em comum, e o número de linhas fora dela é reportado.
- O formato das colunas do log da sombra e a ordem dos campos; os nomes dos arquivos de saída de `scripts/experiments/ne_wind_combo.py`.
- Em dia com a corrida do IFS ENS e sem o plano, EV é emitido com as 4 colunas NaN e o dia é contado; em dia sem a corrida, não há emissão.

### Como rodar (a criar depois do commit deste registro)

```
PYTHONPATH=src:scripts python scripts/experiments/ne_wind_combo.py --stage describe
PYTHONPATH=src:scripts python scripts/shadow.py scoreboard
```

## Resultado

Gerado por `scripts/experiments/ne_wind_combo.py --stage describe` em 2026-10-22. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a combinação vira sombra (portão G82), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. As leituras que o texto deixou ao código estão em "Desvio do pré-registro", gravado antes de qualquer número. Os testes de vazamento do pré-registro (`tests/scripts/test_ne_wind_combo.py`: corrida e prazos do IFS ENS, plano de D, envenenamento com tolerância zero das duas fontes ao mesmo tempo, controles vermelhos por fonte, junção e placebo único, modelos sem o mês pontuado e produção intacta) passaram, vistos vermelhos com defeito injetado e depois verdes, antes deste número.

Insumos: o quadro de produção da eólica do NE (GFS + IFS + ICON), o realizado de `data/raw/ons/ne_eol` (até 2026-10-12 23:00:00-03:00), o IFS ENS da dynamical.org (935 corridas 00 UTC de 2024-04-01 a 2026-10-22, 51 membros), o plano de corte do ONS do consolidado (`data/raw/ons_programacao/xprev/`, 746 arquivos) com o mapeamento congelado (`config/ons_ne_mapping.csv`), a capacidade SIGA do dia de emissão e o calibrador `mondrian_median_aci`.

### Verificações

- **Igualdade (item 7), tolerância 0:** P contra `operational_d1_preds_eol_b_mnwp.parquet` (2024-10-01..2026-10-11): 17622 linhas, 0 faltantes, maior |Δq50| = 0.00e+00 MW; E contra `arm_E.parquet` da H76a: 17622 linhas em comum (só no estudo 0, só no arquivo 0), maior |Δq50| = 0.00e+00 MW (q0.1 0.0e+00, q0.9 0.0e+00, conf_lo 0.0e+00, conf_hi 0.0e+00); V contra `arm_ne_eol_V.parquet` da H81a: 17622 linhas em comum (só no estudo 0, só no arquivo 0), maior |Δq50| = 0.00e+00 MW (q0.1 0.0e+00, q0.9 0.0e+00, conf_lo 0.0e+00, conf_hi 0.0e+00) → reproduzem.
- Horas pontuadas: 15414 em 646 dias de emissão (2025-01-01..2026-10-11), as mesmas nos cinco braços (realizado, q50 e grade densa finitos em todos; 0 horas da janela com realizado ficaram de fora por isso). As H76a e H81a pontuaram 15414 e 15414 horas.
- **Dias sem a corrida** do IFS ENS: 0 de 646 na janela (nenhum); **sem o plano de D**: 2 (2025-02-14, 2025-03-26); sem nenhum dos dois: 0. Horas pontuadas com as 12 colunas NaN: 0; com as 4 NaN: 48; linhas do quadro com só parte das 12 colunas NaN: 0.

### Portão G82

Ganho = 1 − CRPS_braço / CRPS_ref (CRPS completo, 99 níveis, distribuição alinhada) ou 1 − RMSE_braço / RMSE_ref do q50, IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0). Cobertura, largura e P(y ≤ q50) do intervalo de 80 % calibrado e recortado.

| braço | CRPS (MW) | RMSE q50 (MW) | ganho CRPS vs P | ganho RMSE vs P | CRPS 2025 vs P | CRPS 2026 vs P | cobertura 80 % | largura (MW) | P(y ≤ q50) |
|---|---|---|---|---|---|---|---|---|---|
| P | 1121.7 | 2106.9 | — | — | — | — | 0.803 | 5032 | 0.614 |
| E | 1098.8 | 2042.7 | +2.04 % [+0.52; +3.71] | +3.04 % [+1.41; +4.79] | +2.47 % [+0.54; +4.87] | +1.44 % [-0.68; +3.85] | 0.805 | 4967 | 0.594 |
| V | 1092.9 | 2023.5 | +2.57 % [+1.38; +3.76] | +3.96 % [+2.59; +5.46] | +3.01 % [+1.27; +4.98] | +1.95 % [+0.55; +3.25] | 0.803 | 4986 | 0.593 |
| EV | 1066.1 | 1960.4 | +4.96 % [+3.27; +6.81] | +6.95 % [+5.21; +8.80] | +6.17 % [+4.36; +8.57] | +3.24 % [+0.44; +6.22] | 0.803 | 4864 | 0.574 |
| EVp | 1109.7 | 2061.1 | +1.07 % [-0.15; +2.45] | +2.17 % [+0.96; +3.72] | +1.94 % [-0.02; +4.03] | -0.15 % [-1.46; +0.93] | 0.802 | 4969 | 0.603 |

EV contra cada referência (CRPS completo; RMSE do q50), total e por ano:

| referência | CRPS total | RMSE total | CRPS 2025 | CRPS 2026 | RMSE 2025 | RMSE 2026 |
|---|---|---|---|---|---|---|
| P | +4.96 % [+3.27; +6.81] | +6.95 % [+5.21; +8.80] | +6.17 % [+4.36; +8.57] | +3.24 % [+0.44; +6.22] | +7.26 % [+5.02; +9.92] | +6.51 % [+3.93; +9.19] |
| E | +2.97 % [+1.97; +4.07] | +4.03 % [+2.84; +5.36] | +3.79 % [+2.53; +5.48] | +1.83 % [+0.58; +3.02] | +4.80 % [+3.15; +6.80] | +2.91 % [+1.57; +4.31] |
| V | +2.45 % [+0.86; +4.23] | +3.12 % [+1.51; +4.92] | +3.26 % [+1.56; +5.51] | +1.32 % [-1.33; +4.12] | +3.26 % [+1.62; +5.50] | +2.92 % [+0.13; +5.86] |
| EVp | +3.92 % [+2.25; +5.80] | +4.89 % [+3.31; +6.72] | +4.31 % [+2.48; +6.69] | +3.39 % [+0.60; +6.40] | +4.37 % [+2.65; +6.78] | +5.61 % [+3.05; +8.59] |

(365 dias em 2025 e 281 em 2026.)

| item | critério | EV | resultado |
|---|---|---|---|
| 1 | ganho de CRPS de EV contra P ≥ 2 % e IC > 0 | +4.96 % [+3.27; +6.81] | vale |
| 2 | EV contra E e contra V com IC > 0 | E +2.97 % [+1.97; +4.07]; V +2.45 % [+0.86; +4.23] | vale |
| 3 | ganho de RMSE do q50 contra P com IC > 0 | +6.95 % [+5.21; +8.80] | vale |
| 4 | ganho de CRPS pontual > 0 em 2025 e em 2026 | 2025 +6.17 %; 2026 +3.24 % | vale |
| 5 | EV contra o placebo EVp com IC > 0 | +3.92 % [+2.25; +5.80] | vale |
| 6 | cobertura de 80 % de EV em 0,80 ± 0,03 | 0.803 | vale |
| 7 | P, E e V reproduzem os caches e os braços (|Δq50| 0) | 0.00e+00 MW | vale |

**Resultado de G82:** **vale**: `ne_wind_combo` pode ser declarada em `config/shadow.toml` (H82b), por commit à parte, depois de G82 gravado e das duas condições de start das fontes (`ne_ens` e `plan_cut_state`).

<!-- G82 {"holds": true, "items": {"1_crps_vs_P": true, "2_vs_sources": true, "3_rmse_vs_P": true, "4_years": true, "5_placebo": true, "6_cover": true, "7_equality": true}, "family": false} -->

### Família de Holm (relato)

Recorte 2026-01-01..2026-10-12 (281 dias, 6654 horas), EV contra P, E e V (CRPS completo; RMSE do q50): P +3.24 % [+0.44; +6.22]; +6.51 % [+3.93; +9.19]; E +1.83 % [+0.58; +3.02]; +2.91 % [+1.57; +4.31]; V +1.32 % [-1.33; +4.12]; +2.92 % [+0.13; +5.86]. A entrada pede G82 e os seis limites inferiores > 0, e isso não se cumpre: a sombra, se existir, fica descritiva (`family = false`) e m não muda.

### Descritivas (não decidem)

Cobertura do intervalo de 80 %, largura média (MW) e P(y ≤ q50), total e por bloco de 6 h-alvo (00–05, 06–11, 12–17, 18–23):

| braço | cobertura (total; blocos) | largura (total; blocos) | P(y ≤ q50) (total; blocos) |
|---|---|---|---|
| P | 0.803; 0.805 / 0.801 / 0.800 / 0.805 | 5032; 5125 / 5015 / 4732 / 5256 | 0.614; 0.511 / 0.717 / 0.682 / 0.545 |
| E | 0.805; 0.809 / 0.799 / 0.803 / 0.809 | 4967; 5103 / 5087 / 4610 / 5066 | 0.594; 0.493 / 0.687 / 0.664 / 0.533 |
| V | 0.803; 0.806 / 0.801 / 0.801 / 0.804 | 4986; 5137 / 4930 / 4681 / 5193 | 0.593; 0.497 / 0.687 / 0.663 / 0.526 |
| EV | 0.803; 0.809 / 0.798 / 0.800 / 0.806 | 4864; 4842 / 4917 / 4619 / 5078 | 0.574; 0.474 / 0.657 / 0.646 / 0.518 |
| EVp | 0.802; 0.802 / 0.800 / 0.800 / 0.805 | 4969; 5059 / 5025 / 4664 / 5128 | 0.603; 0.517 / 0.689 / 0.668 / 0.538 |

Aditividade (ganho pontual de CRPS contra P): E +2.04 %, V +2.57 %, E + V +4.61 %, EV +4.96 %. RMSE do q50 de EV contra E: +4.03 % [+2.84; +5.36]; contra V: +3.12 % [+1.51; +4.92].

Ganho de EV contra P por tercil de `ens_sd` médio dos três sítios no dia (cortes 1.026 e 1.190):

- baixa (216 dias): CRPS +3.20 % [+0.24; +5.65], RMSE +6.93 % [+4.06; +9.56].
- média (215 dias): CRPS +6.57 % [+4.05; +9.23], RMSE +7.27 % [+4.31; +9.90].
- alta (215 dias): CRPS +4.97 % [+2.56; +8.08], RMSE +6.65 % [+3.99; +9.82].

Ganho de EV contra P por tercil de `plan_sin_dia` nas horas pontuadas (cortes 0.046 e 0.148):

- baixo (216 dias): CRPS +6.09 % [+3.34; +9.58], RMSE +6.44 % [+3.29; +10.07].
- médio (214 dias): CRPS +4.41 % [+1.56; +7.06], RMSE +6.02 % [+3.62; +8.93].
- alto (214 dias): CRPS +4.08 % [+0.42; +7.14], RMSE +8.13 % [+4.42; +11.03].
- sem fonte (2 dias): CRPS +21.84 % [+18.33; +24.26], RMSE +23.27 % [+14.20; +27.11].

Importância (ganho, somado nos três quantis) no último ajuste de EV (mês 2026-10-01, 76 colunas): as 12 do IFS ENS somam 21.9 % e as 4 do plano 4.3 %; por coluna: `ens_mean_fortaleza` 2.5 % (posição 8), `ens_p10_fortaleza` 0.8 % (posição 33), `ens_p90_fortaleza` 2.9 % (posição 6), `ens_sd_fortaleza` 0.6 % (posição 41), `ens_mean_mossoro` 1.6 % (posição 16), `ens_p10_mossoro` 0.5 % (posição 46), `ens_p90_mossoro` 3.8 % (posição 4), `ens_sd_mossoro` 0.8 % (posição 30), `ens_mean_caetite` 1.6 % (posição 17), `ens_p10_caetite` 5.1 % (posição 2), `ens_p90_caetite` 0.9 % (posição 27), `ens_sd_caetite` 0.7 % (posição 35), `plan_ret_h` 0.9 % (posição 29), `plan_sin_h` 0.9 % (posição 28), `plan_sin_dia` 1.4 % (posição 19), `plan_ser_dia` 1.1 % (posição 24); as oito maiores: `same_hour_d1` 24.8 %, `ens_p10_caetite` 5.1 %, `same_hour_d7` 4.1 %, `ens_p90_mossoro` 3.8 %, `dow` 3.4 %, `ens_p90_fortaleza` 2.9 %, `doy_sin` 2.8 %, `ens_mean_fortaleza` 2.5 %.

Contra a referência forte R da H57 (regressão quantílica linear por hora, `alpha` 1e-3, cache `data/processed/strong_baseline/ne_eol_a0.001_*.parquet`; passa pelo calibrador de produção e pelo recorte [0, capacidade]): P CRPS +8.56 % [+5.46; +11.80], RMSE +5.86 % [+1.38; +10.70]; E CRPS +10.43 % [+7.11; +14.22], RMSE +8.72 % [+3.91; +14.10]; V CRPS +10.91 % [+8.13; +14.07], RMSE +9.58 % [+5.33; +14.02]; EV CRPS +13.09 % [+10.02; +16.85], RMSE +12.40 % [+7.95; +17.25].

## Desvio do pré-registro

Escrito em 2026-10-22, **antes** de qualquer código de estudo e de qualquer número do portão (nenhum modelo com as 16 colunas foi ajustado; nenhum CRPS, RMSE, cobertura, ganho de EV ou de EVp foi calculado; a única leitura de dado real foi a lista de arquivos de `data/processed/ne_ifs_ens/`, `data/processed/plan_cut_state/` e `data/processed/strong_baseline/`, com as colunas e o intervalo de dias dos braços já gravados), num commit sozinho. A seção "## Pré-registro" não muda (sha256 `6e713878abff…e9623`). São leituras que o texto deixou ao código, ou que ele torna ambíguas; nenhuma muda o método, as colunas, os braços, as métricas ou o portão.

1. **Código importado, não copiado.** Do `ne_ifs_ens.py`: `member_speeds`, `ens_features`, `attach` (as 12 colunas `ENS_COLS`), `deliver` (a entrega de produção da eólica do NE), `real_world` (o quadro de produção, o IFS ENS em disco e a capacidade SIGA do dia de emissão). Do `plan_cut_state.py`: `plan_columns`, `attach` (as 4 colunas `COLS`), `Serie`, `ne_codes` (mapeamento congelado, sha256 conferido), `equality_with_tol` (tolerância exatamente 0). De `sol_twostage`: `placebo_days`. Nenhuma fórmula das duas fontes é reescrita; o estudo só as junta.
2. **Ordem e nomes das colunas.** Features de EV = as de produção, depois as 12 do IFS ENS (`ens_{mean,p10,p90,sd}_{fortaleza,mossoro,caetite}`, nessa ordem), depois as 4 do plano (`plan_ret_h`, `plan_sin_h`, `plan_sin_dia`, `plan_ser_dia`). Não há colisão: o estudo para se um nome das 16 já existe no quadro de produção. As 4 colunas do plano usam, como na H81a, a coluna `scale` do quadro de produção como capacidade do dia (limiar de 1 %) e os pontos NE de eólica do mapeamento congelado.
3. **Junção.** O quadro de EV é o de produção com as 12 colunas juntadas por (dia de emissão, hora) e depois as 4, ambas com `attach` das fontes; o estudo confere que o número de linhas e o índice não mudam e que não há chave repetida. Em dia com a corrida do IFS ENS e sem o plano (ou o contrário), as colunas da fonte ausente ficam NaN e a linha entra, como nas H76a e H81a (a regra de "não há emissão sem a corrida" vale para a sombra da H82b, não para o histórico); os dias sem corrida e sem plano são contados.
4. **Placebo EVp.** `sol_twostage.placebo_days` sobre as 16 colunas de uma vez (semente 0, um gerador, meses em ordem, uma permutação para as 24 horas), sobre todos os dias de emissão do quadro de produção, no treino e na previsão. Os dias do quadro são os mesmos das H76a e H81a, então a permutação é a mesma do Ep e do Vp; o teste de junção confere que cada dia recebe as 16 colunas de **um único** dia doador.
5. **Igualdade (item 7).** Tolerância exatamente 0 (`EQ_TOL = 0.0`). P: o q50 cru de P contra `operational_d1_preds_eol_b_mnwp.parquet` (linhas do cache), e P contra `operational_d1.walk_forward` com `assert_frame_equal(check_exact=True)`. E e V: o braço entregue (q0.1, q0.5, q0.9, `conf_lo`, `conf_hi`) contra `arm_E.parquet` e `arm_ne_eol_V.parquet`, nas linhas (dia, hora) em comum; o item usa o |Δq50| máximo e o estudo reporta também os demais e o número de linhas fora da comum de cada lado. Se o cache de produção tiver dias que o quadro não tem, ou o contrário, vale a regra do cache de P das H76a e H81a (o cache manda: linha sua faltante no estudo é falha).
6. **Linhas pontuadas.** As de 2025-01-01..2026-10-12 com realizado, q50 e grade densa finitos nos **cinco** braços (P, E, V, EV, EVp). Os braços E e V das H76a e H81a pontuavam sobre os seus três e quatro braços; aqui os cinco, o que pode mudar uma linha ou outra, e o estudo reporta quantas.
7. **IC.** CRPS completo com `night_blend.crps_block_skill`, RMSE do q50 com `models.d1.block_bootstrap_skill`: bloco móvel de 7 dias, 1000 sorteios, semente 0, como nas H75 a H81. Para EV contra E, V e EVp, a referência é o braço em questão no lugar de P, com a mesma reamostragem.
8. **Descritivas.** Cobertura, largura e P(y ≤ q50) por bloco de 6 h-alvo como na H76a; o ganho de EV contra P por tercil de `ens_sd` (média dos três sítios no dia, tercis sobre os dias pontuados, o grupo "sem corrida" à parte) e por tercil de `plan_sin_dia` (sobre as horas pontuadas, o grupo "sem plano" à parte); importância = soma do ganho dos três boosters quantílicos no ajuste do último mês de EV. A referência forte R (H57) da eólica do NE não está em cache (`data/processed/strong_baseline/` só tem as usinas, e a H76a já declarou o mesmo), então fica sem número.
9. **Família de Holm.** O estudo reporta, para o recorte 2026-01-01..2026-10-12, os seis IC (CRPS e RMSE de EV contra P, E e V) e se G82 vale; "entra na família" = G82 vale e os seis limites inferiores > 0. É só um relato: a entrada é por commit à parte, e o veredito é do Tier 1.
10. **Testes de vazamento.** Em `tests/scripts/test_ne_wind_combo.py`, com mundo sintético (o quadro de produção por `build_d1_frame`, o IFS ENS sintético e os arquivos do plano sintéticos nos formatos do consolidado e da cópia ao vivo). A cópia ao vivo entra pelas colunas lidas dela (`plan_columns(..., "live")`), o único uso dela na H82a, como na H81a (item 11 do desvio dela); os quantis de EV usam o consolidado. O teste 8 ("a produção fica intacta") vira: P igual a `operational_d1.walk_forward` bit a bit e nenhum insumo alterado (como na H78 e na H81a), pois a H82a não tem log de sombra.
11. **Saídas.** `data/processed/ne_wind_combo/`: `arm_{P,E,V,EV,EVp}.parquet`, `dense_{P,E,V,EV,EVp}.npy`, `cols.parquet` (as 16 colunas), `gate.json` (resultados, igualdade, veredito); a seção "## Resultado" é gerada pelo script e gravada só se o sha256 do pré-registro confere.
12. **Correção do item 8, escrita depois do primeiro número do portão.** O item 8 disse que a referência forte R (H57) da eólica do NE não estava em cache. Estava: `data/processed/strong_baseline/ne_eol_a*.parquet` (cinco `alpha`; eu só olhei os dez primeiros nomes da listagem, que eram das usinas). O erro foi achado depois da primeira execução de `--stage describe`, que já tinha gravado o portão G82, e por isso esta correção **não** vem antes de um número, ao contrário dos itens 1 a 11. A descritiva "skill de EV contra R" (que o registro pede se R estiver em cache) foi adicionada ao código (commit d3fda3b) e o estágio foi repetido; ela não entra em nenhum item do G82 e não muda braço, coluna, métrica ou portão (os números do portão da segunda execução são idênticos aos da primeira, e a igualdade com os caches continua em |Δq50| = 0). R é o `alpha` primário 1e-3, passado pelo calibrador de produção e pelo recorte [0, capacidade SIGA do dia]; o P contra R dá +8,56 % de CRPS, o número da H57.

## Declaração da sombra (2026-11-23)

**Estado.** Declarada em 2026-11-23, por commit à parte, depois do G82 (gravado na seção "Resultado") e das duas condições de start das fontes: a `ne_ens` emite desde 2026-10-23, e a paridade consolidado × cópia ao vivo da `plan_cut_state` foi gravada com 37 dias e diferença zero (`docs/results/plan_cut_state.md`, seção "Paridade", commit `2ff8b9b7`); a `plan_cut_state` é declarada no commit anterior a este. Decisões do autor em 2026-11-23, citadas literalmente: sobre a família, "Confirmo m = 15 (Recommended)" (a `plan_cut_state` entra, esta fica fora); sobre o passo de refit em `.github/workflows/refit-monthly.yml`, "Sim, cobre (Recommended)". O histórico do plano (o arquivo congelado da `plan_cut_state` mais as cópias ao vivo depois dele) e o `start` 2026-11-25 foram aceitos pelo autor na mesma data.

**O que o registro decidiu, e é seguido.**

- `config/shadow.toml`: `name = "ne_wind_combo"`, `scope = "ne"`, `techs = ["eol"]`, `primary = "crps"`, **`family = false`**, sem `versus`, `status = "active"`, **`start = "2026-11-25"`**.
- **Família de Holm.** A entrada pedia G82 e os seis limites inferiores > 0 no recorte 2026-01-01..2026-10-12 (EV contra P, E e V, CRPS completo e RMSE do q50); EV contra V em CRPS completo deu +1,32 % [−1,33; +4,12], e o relato da seção "Resultado" já dizia `family = false`. A sombra é **descritiva**: pontuada e mostrada pelo placar, fora do Holm; **m continua 15** (com a célula da `plan_cut_state`), contado pelo placar sobre `config/shadow.toml` (`tests/scripts/test_shadow_combo.py::test_it_is_scored_outside_the_family_and_m_stays_fifteen`).
- **Receita = braço EV da H82a:** a receita de produção da eólica do NE (GFS + IFS + ICON, `_PARAMS` sem ajuste, refit mensal, início de treino 2024-03-01) mais as 12 colunas do IFS ENS da H76 (as mesmas da `ne_ens`, `ne_ifs_ens.ENS_COLS`) e depois as 4 do plano da H81 (`plan_cut_state.COLS`), nessa ordem, sem colisão de nomes, pelos construtores das duas fontes (importados, não reescritos); o calibrador de produção (`mondrian_median_aci`) sobre a semente walk-forward do braço EV mais os logs próprios; o recorte em [0, capacidade].
- **Dado ao vivo:** IFS ENS, a corrida das 00 UTC de D completa na dynamical.org, lida na emissão pela **mesma leitura** da `ne_ens` (`shadow.py emit-ens`, a variante está em `LATE_NE_VARIANTS`: nenhuma segunda busca); sem ela, **não há emissão** naquele dia, nunca se preenche depois e nunca se usa outra corrida. Plano: a cópia `data/ons_forecast/<D>.csv.xz` do dia D como ela está na emissão, pelo mesmo leitor da `plan_cut_state` (`shadow.plan_input`); com a corrida e sem a cópia (ou com a cópia ilegível, ou com o cabeçalho `source` de outro dia), é **emitida com as 4 colunas NaN** e o dia conta; nunca outro dia, nunca o plano de D+1. Nenhum passo novo no `forecast-daily.yml`: o passo da `ne_ens` já chama `shadow.py emit-ens`, que emite todas as variantes tardias.
- **Log** write-once em `data/forecasts/shadow/ne_wind_combo/D+1_<D>.parquet`: as colunas de produção (com `issued_at` = o relógio da emissão tardia, antes da primeira hora-alvo), `variant`, as 12 colunas e a origem da corrida (`ens_source`, `ens_run`, `ens_snapshot`, `ens_points`, as mesmas da `ne_ens`), as 4 colunas do plano e a identificação do arquivo ao vivo (`plan_status`, `plan_day`, `plan_source`, `plan_last_modified`, `plan_sha256`, `plan_file_sha256`, como na `plan_cut_state`). A reemissão lê as duas fontes do próprio log; a variante nunca é feita por backfill.
- **Isolamento:** a falha da sombra é um `::warning::` dentro do passo tardio; não muda o log nem a saída da produção, e não impede a `ne_ens`, que sai da mesma leitura.
- **Item 4 da aceitação** (EV contra cada uma das sombras `ne_ens` e `plan_cut_state`, diferença média de CRPS completo < 0, estimativa pontual, sem teste): lido dos logs das três sombras nos dias de emissão em comum, na data da leitura; nenhuma máquina nova no placar (não há `versus`).

### Histórico de treino das 16 colunas

- **As 12 do IFS ENS:** o que a `ne_ens` usa, sem dado novo: o arquivo commitado `data/operational/ifs_ens/features.parquet` e, depois dele, as colunas dos logs da `ne_ens` e desta sombra (`shadow_ens.history`; as duas gravam as mesmas colunas da mesma leitura; o precedente é o da `ne_ens_mos`).
- **As 4 do plano:** o histórico da `plan_cut_state`: o arquivo `data/operational/plan_cut_state/ne_eol_cols.parquet` (sha256 `d402ac472032fda876f10c3571779a0c7c4ad79b6c519c4883a428938d842c44`, congelado, dias de emissão 2024-10-01..2026-10-18, igual bit a bit às colunas da H81a nos 738 dias em comum) e, depois dele, as cópias ao vivo de `data/ons_forecast/` pelo mesmo `plan_columns(..., "live")`, com o `scale` do quadro do refit. Leitura que o registro deixa ao código ("O treino usa os históricos da H82a"), com o precedente da `ne_ens` e a paridade de 37 dias com diferença zero (`2ff8b9b7`).

### Leituras que o registro deixa ao código, fixadas aqui antes de qualquer emissão

1. **Ordem e nomes:** as features de produção, depois `ens_{mean,p10,p90,sd}_{fortaleza,mossoro,caetite}`, depois `plan_ret_h`, `plan_sin_h`, `plan_sin_dia`, `plan_ser_dia` (a do item 2 do desvio); o log segue a mesma ordem (as colunas da `ne_ens`, depois as do plano).
2. **Start:** o registro diz "o dia seguinte ao commit que declara"; o push do integrador é de 2026-11-24 e a regra do `config/shadow.toml` pede um `start` no dia do merge ou depois: `start` 2026-11-25, o mesmo da `plan_cut_state`.
3. **Semente:** o walk-forward do braço EV (`data/processed/ne_wind_combo/arm_EV.parquet`, dias de emissão 2024-10-01..2026-10-11) cortado antes do `start`, no formato `HISTORY_COLS`, escrito uma vez (`eol_combo_seed.parquet`); o histórico do calibrador tem o buraco de 2026-10-12 a 2026-11-24 até os logs próprios.
4. **Logs que estendem o histórico do IFS ENS:** os da `ne_ens` e os desta sombra (o precedente da `ne_ens_mos`); a alternativa literal, só os da `ne_ens`, difere apenas num dia em que a `ne_ens` falhe e esta não.
5. **Artefato:** `data/operational/models/shadow/eol_combo.json.gz` (variante `ne_wind_combo` de `scripts/train_shadow.py`), pelo portão de promoção de produção quando já houver um ativo, como a `ne_ens`; refit mensal no passo próprio do `refit-monthly.yml` (`Refit shadow ne_wind_combo`, `continue-on-error`, descarte só de `*eol_combo*`, alerta).
6. **O primeiro artefato é do mês 2026-10** (`trained_through` 2026-09-30 23:00), pela mesma razão e com a mesma conferência da `plan_cut_state` (seção "Declaração da sombra" de `plan_cut_state.md`, item 9 das leituras): os caches de NWP locais terminam em 2026-10-24 e o Mac não busca no Open-Meteo; o treino corta a geração do ONS em `obs_cutoff(mês)`, o que não muda nenhuma linha do ajuste (refazer assim o `eol_ens` de 2026-10 dá o mesmo `train_data_sha256` do artefato de 2026-10-22). `check_model_age` o aceita de 2026-11-25 a 2026-11-30, com aviso; o refit do CI em 2026-12-01 o substitui.

### Conferências antes da declaração

Tudo offline (`NEML_NWP_OFFLINE=1`, `HF_HUB_OFFLINE=1`), `OMP_NUM_THREADS=1`.

1. **Testes** (`tests/scripts/test_shadow_combo.py`, 25, vistos vermelhos contra o código sem a variante, 19 falhas, e verdes depois): a emissão pelo passo da `ne_ens` com uma leitura só da corrida, as 12 colunas iguais às da `ne_ens` e as 4 do `plan_columns` do estudo; o log write-once; o envenenamento do futuro com tolerância zero (todo plano de programação ≥ D+1, as corridas de D−1 e D+1 no servidor e a revisão do realizado depois da emissão) não muda nada, e envenenar o plano de D muda as colunas e os quantis; um controle vermelho permanente (o leitor que toma o plano de D+1) é apanhado; sem a corrida completa (ausente, incompleta, servidor fora) não há emissão, e um horário seguinte com a corrida emite; com a corrida e sem a cópia de D, ou com o cabeçalho de outro dia, é emitida com as 4 NaN; uma exceção na busca, no plano, no emissor ou na reemissão da produção não muda a produção, e a `ne_ens` sai da mesma leitura quando só esta falha; a reemissão é bit a bit, mesmo com o arquivo mudado depois, e um log adulterado em qualquer das duas fontes a reprova; nunca há backfill; o quadro de treino é o histórico da `ne_ens` e depois o do plano, na ordem do braço EV; o artefato de um mês reproduz o ajuste do braço EV (`fit_month_model`, diferença 0); a semente é cortada antes do `start`; o registro, fora da família, m = 15; o passo diário da `ne_ens` sem mudança; o passo do refit.
2. **Mutante:** com o leitor ao vivo trocado para o arquivo de D+1, o teste de envenenamento desta sombra falha (q10 diferente em 100 % das horas); o código voltou ao original.
3. **O artefato de 2026-10** (commit seguinte ao da declaração, treinado pelo código dela: `git_sha` `a218723f`, o id da declaração antes do rebase sobre a main de 2026-11-23; refeito no id novo da declaração, o artefato sai igual nos boosters, nas features, nos quantis e em todo o meta, salvo `git_sha` e `created_at`, e `tests/experiments/test_train_cut.py` confere o mesmo em qualquer commit da main). `eol_combo`, sha256 `f1eb290cd7e830465b459c760bb91cff1e04fe602b9d24530cdaed162598448c`, mês 2026-10, `trained_through` 2026-09-30 23:00, LightGBM 4.7.0, 76 features (as 60 de produção, as 12 do IFS ENS e as 4 do plano, nessa ordem), `train_data_sha256` `5b82f692953e150d…`, 22 343 linhas no ajuste. Comando: `scripts/train_shadow.py --variant ne_wind_combo --month 2026-10-01` com a geração cortada em `obs_cutoff(2026-10-01)` (`scripts/experiments/train_cut.py`, item 6 das leituras; `tests/experiments/test_train_cut.py` refaz o artefato com ele e confere `train_data_sha256`, `features_sha256` e `trained_through` (vermelho com o invólucro sem o corte: o filtro de buracos recusa, 3,8 % > 3 %)), `NEML_NWP_OFFLINE=1`, 5,3 s de parede, pico de 0,53 GB. **Determinismo contra um treino anterior:** um treino de antes do commit (mesmo código, outro `git_sha`, descartado) deu os mesmos boosters e o mesmo `train_data_sha256`. **É o ajuste de outubro do braço EV:** a importância (ganho, somado nos três quantis) é a que a H82a registrou para o ajuste de 2026-10-01 (seção "Resultado"): as 12 do IFS ENS somam 21,9 % e as 4 do plano 4,3 %; as oito maiores, na mesma ordem, `same_hour_d1` 24,8 %, `ens_p10_caetite` 5,1 %, `same_hour_d7` 4,1 %, `ens_p90_mossoro` 3,8 %, `dow` 3,4 %, `ens_p90_fortaleza` 2,9 %, `doy_sin` 2,8 %, `ens_mean_fortaleza` 2,5 %. **Semente:** igual ao braço EV (`arm_EV.parquet`, colunas `HISTORY_COLS`), 17 622 linhas, dias de emissão até 2026-10-11.
4. **Custo da emissão.** Medido com o ensaio do passo tardio (`shadow.rehearse_ens`) do dia 2026-10-22 (a última corrida guardada em `data/raw/ifs_ens/runs/`, a cópia ao vivo do plano de 2026-10-22 com `plan_status = ok`), alternando a `ne_ens` sozinha e a `ne_ens` com esta sombra (A, B, A, B), carga média de 3,0 a 3,3: a sombra soma **0,50 a 0,53 s** ao passo (3,19 a 3,20 s sem ela, 3,70 a 3,72 s com ela) e cerca de 7 MB ao pico de memória (0,31 → 0,32 GB). O ensaio lê a corrida do arquivo, então o tempo da leitura na dynamical.org, que é o mesmo para as duas sombras (uma leitura só), não está nesses números; o passo tem 10 min de limite. As 12 colunas e a corrida do log desta sombra são iguais às do log da `ne_ens` do mesmo ensaio.
5. **Arquivo ao vivo ilegível (2026-11-23, na revisão da integradora):** como na `plan_cut_state` (item 5 das conferências de lá), pelo mesmo leitor: o arquivo que existe e não se lê é sem cópia do plano, as 4 colunas NaN, `plan_status = unreadable`, emitida. Teste: o caso de "sem a cópia de D" ganhou o arquivo que não é xz (vermelho antes, `LZMAError`, e verde depois). 26 testes no arquivo.

### Decisões em aberto para o autor

- **Logs que estendem o histórico do IFS ENS** (item 4 das leituras): os da `ne_ens` e os desta sombra, como a `ne_ens_mos`, ou só os da `ne_ens`. O pré-registro não diz.
- **Buraco do calibrador** de 2026-10-12 a 2026-11-24 (item 3 das leituras), como na `plan_cut_state`. O pré-registro fixa a janela de aquecimento de produção, mas não diz como preencher esse buraco.
- **Artefato de 2026-10 até o refit de dezembro** (item 6 das leituras): a alternativa é disparar o `refit-monthly.yml` antes de 2026-11-25, como na `plan_cut_state`. A integradora (a 67) não leva ao autor agora e recomenda não disparar: o artefato de 2026-10, com o aviso declarado do `check_model_age`, vale até o refit de 2026-12-01.
- **Site e digest (resolvida):** a variante entrou em `SHADOWS_BARRED` de `src/api/results_view.py` (a linha 137 deste documento barra o site) e em `VARIANT_DOC` de `scripts/weekly_digest.py` no commit da integradora (a 67), com a edição autorizada pelo autor em 2026-11-23: "Autorizo (Recommended)". As regras de abandono desta hipótese ainda não estão no digest, como as da `ne_ens`.
