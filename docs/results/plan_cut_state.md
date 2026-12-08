# O plano de corte do ONS para o dia D como estado do corte da D+1 (H81)

## Pré-registro

Escrito em 2026-10-22 **antes** de qualquer código de estudo e de qualquer número desta hipótese. Nenhuma das quatro colunas abaixo foi montada, nenhum modelo com elas foi ajustado e nenhum CRPS, RMSE, cobertura ou ganho de V (definido abaixo) foi calculado antes do congelamento deste texto. Os únicos números vistos são os da checagem descritiva diária de `curtailment_signals_research.md` (declarados em "Origem da hipótese, e o que ela já viu"). Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo (`scripts/shadow.py scoreboard`), com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** (item 7), antes do código.

O estudo tem duas partes, registradas juntas: **H81a**, retrospectiva e de desenvolvimento, que só decide se a variante vira sombra; e **H81b**, prospectiva, a única com poder de veredito.

### Origem da hipótese, e o que ela já viu

É a candidata 1 do ranking de `curtailment_signals_research.md` (2026-10-22): o corte planejado do ONS para o dia D, do SIN e da série, como estado do corte com defasagem 1. O mecanismo está documentado: o ENE (excedente energético) é controle de frequência em carga leve, e a execução é um **rateio no SIN inteiro**, proporcional ao ponto de partida de cada usina (NT-ONS DOP 0022/2025, "Critérios para Gestão de Excedentes Energéticos"). Por isso o regime de corte de um dia persiste para o seguinte em todo o país, e o plano de D diz algo sobre D+1 que o corte realizado de D−1 não diz.

O que já foi visto, e que esta hipótese declara:

- **Checagem descritiva diária** (`curtailment_signals_research.md`, script de rascunho fora do repositório): logística walk-forward com refit mensal, base `logit(trail30)` + corte realizado de D−1 + fim de semana, alvo "corte relevante da usina em D+1" (mais de 5 % da energia potencial, todos os motivos), 560 dias (2025-04..2026-10). Somar o corte planejado de D do SIN inteiro (`ne_D`, um número por dia, forma linear) levou a AUC da Cacimbas de ~0,60 (`y_lag2` 0,602; `trail30` 0,600) a 0,701 e o BSS foi +0,017 [+0,011; +0,022]; na Malhadinha a AUC foi de 0,699 (`trail30`) a 0,700 e o BSS +0,008 [+0,004; +0,013]. O corte planejado da própria usina em D (`pl_D`) deu AUC 0,691 e 0,690, BSS +0,011 [+0,007; +0,015] e +0,004 [+0,002; +0,007]. O teto, o plano do próprio D+1 (`pl_T`, que só sai depois da emissão), deu AUC 0,775 e 0,788. Correlação de Spearman com os MWh de ENE de D+1 na Cacimbas: `ne_D` +0,26, `pl_D` +0,33, `y_lag2` +0,13. Essa checagem usa o histórico **consolidado**, um escalar por dia e outro alvo (probabilidade de corte, não a quantila de potência); **nenhuma série do NE foi examinada** e **nenhum CRPS de V foi calculado**.
- **H78** (`sol_twostage.md`): na solar do NE, o oráculo da retenção daria +40,4 % de CRPS completo, mas a retenção prevista (por NWP, calendário e corte realizado) perdeu da produção (−2,78 % [−5,18; −0,39]); o gargalo é prever a retenção. O plano de D é um sinal de retenção que a H78 não tinha.
- **H68** (`ons_night_blend.md`, produto `night_blend`): o plano de **D+1**, publicado ~19 h de D, depois da emissão das 13 h, combinado com a D+1; o portão G68 valeu na NE eólica e na NE solar, e a Cacimbas falhou por pouco (RMSE do q50 +0,79 % [−0,09; +1,46] contra a D+1, linha da H68 no ledger). Aqui o plano usado é o de **D**, que já existe às 13 h de D.
- **`curtailment_d1.py`** (relatório em `data/processed/curtailment_d1_report.md`, citado no ledger): quatro colunas de estado do **corte realizado** (defasagens 1 e 2) somadas ao modelo da solar do NE não ganham (Δskill −0,001 e +0,007 [−0,000; +0,013], placebos entre −0,002 e +0,001). É corte realizado, não planejado.
- **H65, H74 e `curtailment_risk.md`** (P(corte) por logística: BSS +0,043, IC −0,025 a +0,110, sem bater a taxa móvel de 30 dias): todas usam NWP, calendário e corte realizado até D−1; nenhuma lê o plano do ONS.

O que esta hipótese tem de diferente: (i) a informação é **do sistema** (programação do operador), não da meteorologia local; (ii) entra como **quatro colunas horárias** nas receitas de produção, onde o LightGBM quantílico as usa de forma não linear junto com o NWP, e não como um escalar diário em logística; (iii) o alvo é o **CRPS completo** da potência D+1, a métrica do protocolo. Consequências, declaradas antes: (a) o período já foi usado por dezenas de estudos das quatro séries, então o portão G81 é **necessário, nunca suficiente**; (b) o veredito vem **somente** do prospectivo; (c) o ganho diário da checagem (BSS de 0,008 a 0,017) é pequeno e nada garante ganho de CRPS horário.

### Hipótese

O corte planejado pelo ONS para o dia D já está publicado às 13:00 de D: é o arquivo `programacao_x_previsao` de D (`PROGRAMACAO_X_PREVISAO_AAAA_MM_DD.csv` do bucket aberto do ONS), que sai por volta de 17 a 21 h de D−1, com `val_previsao` e `val_programado` por `cod_usinapdp` e por meia hora. Ele carrega o regime de corte de D+1 melhor que o corte realizado de D−1, porque o ENE é rateado no SIN inteiro. Como colunas da receita de produção de cada série, ele reduz o CRPS completo da D+1.

### Séries

Em ordem de prioridade (de execução e de leitura; não é um procedimento sequencial de teste, e a ordem não tem efeito estatístico):

1. **Cacimbas** (`cacimbas`, eólica, `cod_usinapdp` em `ons_pdp_code` de `config/plants.toml`);
2. **Malhadinha** (`malhadinha`, eólica, idem), **controle**: nunca pode piorar;
3. **NE eólica** (`ne_eol`, `ons_hourly`);
4. **NE solar** (`ne_sol`, `ons_hourly`, horas de dia pela máscara do protocolo, `clearsky_ghi > 0`).

Alvo D+1 00 a 23 h, emissão em D 13:00 BRT. Tudo em UTC−3 (Fortaleza). Uma comparação, uma célula e um portão **por série**.

### Dados

- **Plano de D:** `PROGRAMACAO_X_PREVISAO` do dia D, colunas `dat_programacao`, `num_patamar`, `cod_usinapdp`, `val_previsao` (**prev**) e `val_programado` (**prog**), em MW. O patamar 1 é 00:00 a 00:30 BRT do dia `dat_programacao` (alinhamento conferido em `ons_compare.md`); a hora BRT h reúne os patamares 2h+1 e 2h+2 (h = 0..23). A leitura usa `dat_programacao` = D exatamente, **nunca D+1**.
- **Histórico (H81a):** o consolidado de `data/raw/ons_programacao/xprev/` (arquivos `AAAA_MM_DD.csv.gz`, 2024-10-01 em diante), lido pelo mesmo leitor do estudo H61/H68 (`scripts/experiments/ons_compare_ne.py`, `XPREV`), com a coluna `dat_programacao` conservada (o leitor existente a descarta, e o teste 1 abaixo precisa dela). O cache `data/operational/ons_forecast/` (`data.sources.ons.refresh_forecast_cache`, `load_forecast_cache`, só Cacimbas e Malhadinha, hora BRT, a hora sem um dos patamares é descartada) **não** alimenta as colunas: serve a uma checagem de paridade descritiva (ver "Risco declarado").
- **Cópia ao vivo (H81b):** `data/ons_forecast/<D>.csv.xz`, gravada por `scripts/archive_ons_forecast.py` (`read_day`), nomeada pelo dia da programação, write-once, com `Last-Modified`, ETag e sha256 do arquivo baixado; o arquivo do dia D é gravado por volta de 20:30 de D−1 (`archive-ensembles.yml`), antes das 13:00 de D. Existe desde 2026-10-18.
- **NE:** a soma dos pontos do mapeamento congelado `config/ons_ne_mapping.csv` (sha256 `0bfa84f8f48efc26f0015722ff9c81e3172858cd25087ba52b10bed83622c6f3`, o mesmo da H61/H68), com `sub = NE` e `tip` igual à tecnologia da série; os pontos `unmapped` ficam fora. **Série-usina:** o seu `cod_usinapdp`.
- **Capacidade** (limiar da coluna a): `capacity_mw` da usina em `config/plants.toml`; no NE, a `scale` da receita de produção na emissão de D.

### As colunas (fixadas aqui; mudar qualquer item é outro nome e outro registro)

Para a hora-alvo h de D+1, sobre o plano de D. Em todo ponto e patamar, o par (prev, prog) com um dos lados ausente sai das duas somas (numerador e denominador). A parte positiva `(prev − prog)⁺` é tomada **por ponto e por patamar** (a resolução do arquivo) e só depois somada. Cada fração é razão de somas.

- **a) `plan_ret_h`:** a retenção planejada da série na mesma hora h de D, `Σprog / Σprev` (as somas sobre os dois patamares da hora e sobre os pontos da série: o seu `cod_usinapdp`, ou os pontos do NE da tecnologia). NaN quando `Σprev` da hora é menor que 1 % da capacidade, ou quando falta um dos patamares da hora.
- **b) `plan_sin_h`:** a fração de corte planejado do SIN na hora h de D, `Σ(prev − prog)⁺ / Σprev` sobre **todos** os pontos do arquivo (eólica e solar de todos os subsistemas, ~630). NaN se `Σprev` = 0.
- **c) `plan_sin_dia`:** a média simples de `plan_sin_h` nas horas 06 a 17 de D (as 12 horas que começam em 06:00 até 17:00 BRT). NaN se alguma das 12 estiver ausente.
- **d) `plan_ser_dia`:** a fração de corte planejado da própria série no dia D inteiro, `Σ(prev − prog)⁺ / Σprev` sobre os 48 patamares e os pontos da série. NaN se `Σprev` = 0.

Sem arquivo do plano de D (dia sem arquivo, ou ainda não gravado na emissão), as quatro colunas ficam NaN, tratado nativamente pelo LightGBM, e o número de dias nessa condição é reportado. Nunca se usa o plano de outro dia. As colunas c e d são iguais nas 24 horas-alvo; a e b mudam por hora. As quatro entram como **features do LightGBM quantílico** de cada série; a receita fora delas não muda (próximo item).

### Braços

- **P** = a receita de produção de cada série, recalculada pelo mesmo código do estudo, que tem de reproduzir o cache de produção bit a bit (**|Δq50| máx. 0** em qualquer linha; senão é defeito do estudo e o resultado não é lido). NE: `operational_d1.walk_forward` (modelo b multi-NWP) e o calibrador de `operational_d1.CALIBRATOR` (`mondrian_median_aci` na eólica; `mondrian_median_aci_sunrise` na solar). Usinas: a receita de `scripts/plants_d1.py` (`cached_plant_walk_forward`, viés, mistura com os membros e `make_calibrator(CALIBRATOR[plant.tech])`).
- **V** = P + as 4 colunas acima, **só entre as features do LightGBM**; os parâmetros (`models.d1._PARAMS`, sem ajuste), a grade de quantis, o refit mensal walk-forward, o início de treino, o viés, os membros (AE, N-HiTS e TFT) e a mistura das usinas, o calibrador, a janela de aquecimento e o recorte em [0, capacidade] ficam **os de produção**. Os dias de treino sem plano ficam com as colunas NaN.
- **Vp** (placebo) = V com as mesmas 4 colunas **permutadas entre os dias de emissão dentro de cada mês-calendário** (mecanismo de `scripts/experiments/plants_obs_wind.py::placebo`: linhas inteiras, um gerador, semente 0, meses em ordem; a **mesma** permutação para as 4 colunas e para as 24 horas, no treino e na previsão; não é o `shuffle_days` global de `curtailment_d1.py`).

Mesmas linhas em todos os braços (realizado e q50 finitos em todos).

### H81a: retrospectiva (desenvolvimento, sem veredito)

#### Janela e métricas

Dias de emissão **2025-01-01..2026-10-12**, walk-forward com o refit mensal (nenhum ajuste vê o mês que pontua).

- **Primária:** ganho relativo do **CRPS completo** (99 níveis, distribuição alinhada, a definição do protocolo v3) de V contra P, `1 − CRPS_V / CRPS_P`, IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0; a mesma reamostragem da H75, H77 e H78).
- **Secundária:** ganho relativo do RMSE do q50 de V contra P (`models.d1.block_bootstrap_skill`, mesmo IC).
- **Descritivas (não decidem):** os mesmos ganhos de Vp contra P; os ganhos por ano, por bloco de 6 h-alvo, por dia útil e fim de semana e por tercil de `plan_sin_dia`; cobertura do intervalo de 80 %, largura média e P(y ≤ q50) por bloco; a importância (ganho) das 4 colunas no último ajuste; o número de dias sem plano; o skill de V contra a referência forte R (H57), se R estiver em cache (item 4 da política).

#### Portão G81 (vira sombra?), por série

Calculado por `scripts/experiments/plan_cut_state.py --stage describe`, a criar depois do commit deste registro. Vale em uma série se, ao mesmo tempo:

1. **CRPS completo:** ganho de V contra P ≥ **2 %** (estimativa pontual) **e** IC 95 % de bloco de 7 dias com limite inferior > 0;
2. **RMSE do q50:** ganho de V contra P com IC 95 % de bloco de 7 dias com limite inferior > 0;
3. **Estabilidade:** estimativa pontual do ganho de CRPS completo > 0 em 2025 e em 2026 separadamente;
4. **Placebo:** ganho de CRPS completo de V sobre Vp com IC 95 % de bloco de 7 dias com limite inferior > 0;
5. **Cobertura:** cobertura do intervalo de 80 % de V em 0,80 ± 0,03;
6. **Igualdade:** P reproduz o cache de produção (defeito do estudo acima).

**Malhadinha (controle):** se o CRPS completo de V for pior que o de P com o limite superior do IC do ganho < 0, a **série é rejeitada**: sem sombra, e o fato é gravado. A rejeição retira só a Malhadinha; não é condição das outras séries.

Se G81 vale numa série, `plan_cut_state` é declarada para ela em `config/shadow.toml` (H81b); nas séries em que não vale, a hipótese fica **descritiva**, nada é emitido, e o rótulo máximo é "candidata a sombra" não exercida. O resultado de G81 é gravado na seção "Resultado", por commit, **antes** de qualquer declaração.

#### Risco declarado: consolidado contra cópia ao vivo

O histórico é o consolidado e o ONS regrava arquivos (cerca de 5 % dos arquivos do plano dos últimos 60 dias foram regravados depois de começado o dia-alvo, na pesquisa de 2026-10-22). O treino e o portão leem o consolidado; a emissão lê a cópia ao vivo. **Antes de qualquer veredito**, e quando houver pelo menos 30 dias de sobreposição (`data/ons_forecast/` desde 2026-10-18), mede-se a diferença entre as duas leituras: para as 4 colunas de cada série, a diferença média absoluta, o desvio máximo e a fração de dias com alguma diferença; e, nas usinas, a paridade do plano horário (prev e prog) com `load_forecast_cache`. A medida é **descritiva**: não tem limiar, não decide nada, é reportada junto do veredito, que é lido com ela. A diferença de vintage entre treino e emissão faz parte do que o prospectivo mede, e isso é declarado.

### Vazamento: testes exigidos antes de qualquer número

O código só pode produzir o portão depois de passarem estes testes, todos verificados primeiro em vermelho e depois em verde, no padrão de `test_predictions_ignore_everything_after_the_cutoff` (`tests/scripts/test_curtailment_tournament.py`):

1. **Plano certo.** Para cada dia de emissão D, o arquivo lido tem `dat_programacao` = D em **todas** as linhas (conferido no conteúdo, não só no nome do arquivo); um arquivo cujo conteúdo não é de D vira NaN, nunca é aceito.
2. **Envenenamento do futuro, tolerância zero.** Alterar todo plano com `dat_programacao` ≥ D+1 (no histórico e na cópia ao vivo) e o realizado e todo NWP de horas posteriores ao corte de produção do primeiro dia de um mês do recorte deve deixar as colunas e os quantis de V de todos os dias de emissão até D **idênticos** (diferença zero). Envenenar também o plano de D deve mudá-los, para provar que o teste não é vazio.
3. **Controle vermelho permanente.** Uma versão que lê o plano de D+1 (o arquivo com `dat_programacao` = D+1) tem de ser apanhada pelo teste 2.
4. **Alinhamento e conta.** Com um arquivo sintético, a coluna a da hora h de D+1 vem da hora h de D (patamares 2h+1 e 2h+2); a parte positiva é por ponto e por patamar (uma versão que a toma sobre a soma da hora tem de falhar); par com um lado ausente sai das duas somas; `Σprev` < 1 % da capacidade dá NaN.
5. **Os modelos não veem o mês pontuado** e **a produção fica intacta**: o P do estudo é `operational_d1.walk_forward` e a receita das usinas, bit a bit, e rodar o estudo não altera nenhum insumo da produção.

### H81b: prospectiva (a única com poder de veredito)

Só existe nas séries em que G81 valer. Nome `plan_cut_state` (`config/shadow.toml`), receita = V, `primary = "crps"`, com o mesmo refit mensal.

- **Dado ao vivo:** só a cópia `data/ons_forecast/<D>.csv.xz` do dia D, gravada antes da emissão de D. Sem ela, as colunas ficam NaN naquele dia e o dia é contado; nunca se preenche depois, nunca se usa outro dia nem o plano de D+1. O treino usa o histórico consolidado (o mesmo da H81a), o que é declarado.
- **Start:** o dia seguinte ao commit que declara a sombra (não antes de G81 estar gravado por commit e não antes de a medida de sobreposição, com 30 dias, estar gravada).
- **Log:** write-once em `data/forecasts/shadow/plan_cut_state/`, com `issued_at`, a identificação do arquivo ao vivo (dia da programação, `Last-Modified`, sha256) e as 4 colunas. Falha da sombra nunca afeta a produção.

### Família de Holm (política do ledger, item 6)

A incumbente equivalente é a **produção** de cada série (as outras sombras mudam outra parte da receita; nenhuma é produção). Cada série só entra na família de promoção se V vencer P no recorte 2026-01-01..2026-10-12 da H81a, com IC 95 % de bloco de 7 dias > 0 em CRPS completo **e** em RMSE do q50; o recorte já foi visto pelo portão, e isso é declarado. A família passa de **m = 11 para m = 11 + o nº de células** que entram (de 0 a 4); sem isso, a sombra da série fica **descritiva** (`family = false`) e o m continua 11.

### Comparação PRIMÁRIA

Placar `scripts/shadow.py scoreboard`, dias de emissão a partir do `start`, gravados antes da primeira hora-alvo, com as 24 horas-alvo publicadas e emissão nos dois braços. Uma comparação por série declarada (**H81-C** Cacimbas, **H81-M** Malhadinha, **H81-E** NE eólica, **H81-S** NE solar): V contra a produção, CRPS completo diário. Teste: Diebold-Mariano com variância HAC (lag de 6 dias) e correção HLN (h = 1), `evaluation.significance.dm_test_by_day`, **Holm** sobre a família de promoção inteira na data da leitura.

**Critério de aceitação**, mecânico, n ≥ 90 dias de emissão, todos ao mesmo tempo:

1. diferença média de CRPS completo de V contra a produção < 0 e p de Holm < 0,05;
2. ganho de RMSE do q50 com IC 95 % de bloco de 7 dias que exclui 0;
3. cobertura do intervalo de 80 % em 0,80 ± 0,03 e P(y ≤ q50) em 0,50 ± 0,05 (na solar, nas horas de dia).

Rótulos: 1 a 3 → **candidata a promoção** (nada vira produção por este estudo; mudar a receita servida é decisão do Tier 1 e exige o gate de produção). CRPS significativamente pior (diferença > 0, p de Holm < 0,05) → **rejeitada**. Parada pelas regras de abandono → **abandonada**. O resto → **inconclusiva**. Sem célula, os itens são lidos como descrição. Com n < 90, nada promove.

**Data da leitura:** o 90º dia de emissão válida mais 2 dias (atraso do ONS), uma vez; desliza um dia a cada dia sem emissão válida. Ler antes não dá veredito.

### Critérios de abandono (leitura semanal, só para parar a emissão; não são veredito)

A sombra de uma série passa a `status = "retired"` (os logs ficam) se, em qualquer leitura:

1. **dados:** mais de 15 % dos dias dos últimos 30 sem a cópia ao vivo do plano de D na emissão, com pelo menos 30 dias de janela;
2. **fonte:** o ONS muda o formato, o nome ou a semântica do arquivo `programacao_x_previsao` (colunas, patamares, `dat_programacao`), ou o arquivamento de `data/ons_forecast/` para;
3. **acurácia:** com pelo menos 60 dias, skill de CRPS completo de V sobre a produção ≤ −3 % com limite superior do IC 95 % de bloco de 7 dias < 0;
4. **cobertura:** com pelo menos 60 dias, cobertura do intervalo de 80 % fora de 0,80 ± 0,06;
5. **suplantada ou quebrada:** a receita de produção da série muda, a receita de V muda, ou o artefato fica sem refit além do limite de idade (`check_model_age` recusa) e o refit não é recuperado em 5 dias.

Parar não muda o que já foi emitido: a leitura final usa os dias emitidos, e com n < 90 nada promove.

### O que NÃO conta como evidência

- Qualquer métrica de 2025-01-01..2026-10-12, inclusive o portão G81, a medida de sobreposição e a checagem diária de AUC e BSS de `curtailment_signals_research.md`.
- Qualquer dia anterior ao `start`, por replay ou backfill.
- Leituras com n < 90, leituras semanais e qualquer p-valor delas.
- O braço Vp, os recortes por ano, por bloco, por tipo de dia e por tercil, as correlações e a importância das colunas: descrevem, não decidem.
- Qualquer variante derivada depois de ver resultado (outras colunas ou formas, a parte positiva por hora, outro limiar de 1 %, defasagem 2, só as colunas da série ou só as do SIN, o plano de D+1, a separação ENE e CNF, outras usinas ou subsistemas): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não lê o plano de D+1 (a reemissão da noite é da H68). Não muda a emissão de produção, a receita, o calibrador nem a faixa servida de nenhuma série. Não muda `config/ons_ne_mapping.csv`, `scripts/archive_ons_forecast.py`, `data/ons_forecast/` nem `config/eval_protocol.toml`. Não aparece no site, no digest semanal (`scripts/weekly_digest.py`, salvo a aplicação mecânica destas regras de abandono), nos endpoints nem em produto nenhum antes do veredito. Não reajusta nada depois de ver resultado.

### Fora do escopo

O plano de D+1 (H68), a carga programada e a carga líquida (candidata 2 da pesquisa), o CMO (candidata 3), o balanço DESSEM, o PDO por usina, o uso do plano na retenção da solar em duas etapas (H78) ou no P(corte) da H18, a separação ENE e CNF, outras usinas e séries, e qualquer sinal que não seja o arquivo `programacao_x_previsao` de D.

### Leituras que o registro deixa ao código

- O nome e o escopo da declaração: `config/shadow.toml` aceita um `scope` por variante (`ne` ou `plants`), então `plan_cut_state` pode precisar de duas declarações (`ne` e `plants`); o nome exato de cada uma e o diretório de log seguem a regra do arquivo, sem mudar a receita.
- O formato exato das colunas do log da sombra e a ordem dos campos.
- O reuso, para a leitura de todos os pontos do SIN (b, c), do leitor de `ons_compare_ne.read_xprev` ou de um leitor próprio que conserve `dat_programacao`; qualquer um serve se passar os testes 1 e 4.

### Como rodar (a criar depois do commit deste registro)

```
PYTHONPATH=src:scripts python scripts/experiments/plan_cut_state.py --stage describe
PYTHONPATH=src:scripts python scripts/experiments/plan_cut_state.py --stage parity
PYTHONPATH=src:scripts python scripts/shadow.py scoreboard
```

## Resultado

Gerado por `scripts/experiments/plan_cut_state.py --stage describe` em 2026-10-22. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a variante vira sombra (portão G81), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. As leituras que o texto deixou ao código estão em "Desvio do pré-registro", gravado antes de qualquer número; os testes de vazamento (`tests/scripts/test_plan_cut_state.py`) passaram, vistos vermelhos antes e verdes depois.

Ganho = 1 − CRPS_braço / CRPS_P (CRPS completo, 99 níveis, distribuição alinhada) ou 1 − RMSE_braço / RMSE_P do q50, IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0). Cobertura e P(y ≤ q50) do intervalo de 80 % calibrado e recortado.

### Portão G81 por série

| série | CRPS P | CRPS V | ganho CRPS V vs P | ganho RMSE V vs P | 2025 | 2026 | V vs Vp (CRPS) | cobertura V | igualdade | G81 | família |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Cacimbas | 9.693 | 9.679 | +0.14 % [+0.04; +0.26] | +0.16 % [+0.05; +0.27] | +0.21 % | +0.04 % | +0.17 % [+0.07; +0.28] | 0.800 | sim | **não** | não |
| Malhadinha | 2.663 | 2.660 | +0.12 % [-0.04; +0.27] | +0.09 % [-0.07; +0.26] | +0.04 % | +0.24 % | +0.01 % [-0.17; +0.19] | 0.807 | sim | **não** | não |
| NE eólica | 1121.704 | 1092.885 | +2.57 % [+1.38; +3.76] | +3.96 % [+2.59; +5.46] | +3.01 % | +1.95 % | +1.70 % [+0.45; +2.84] | 0.803 | sim | **sim** | sim |
| NE solar | 495.017 | 493.584 | +0.29 % [-0.90; +1.56] | +0.86 % [-0.38; +2.23] | -1.54 % | +2.54 % | +0.48 % [-0.91; +1.79] | 0.799 | sim | **não** | não |

### Cacimbas

- Itens do G81: 1_crps não, 2_rmse sim, 3_years sim, 4_placebo sim, 5_cover sim, 6_equality sim. Horas pontuadas 15438 em 647 dias (2025-01-01..2026-10-12), as mesmas nos três braços.
- Igualdade: maior |Δq50| de P contra o cache = 0.00e+00 (0 linhas faltantes).
- Recorte 2026-01-01..2026-10-12 (item 6): CRPS +0.04 % [-0.13; +0.20], RMSE +0.00 % [-0.17; +0.14] (282 dias).
- Placebo Vp contra P: CRPS -0.02 % [-0.09; +0.04], RMSE -0.00 % [-0.06; +0.07]. V contra Vp: RMSE +0.16 % [+0.07; +0.26].
- Ganho de CRPS de V contra P por bloco de 6 h-alvo: 00-05 -0.03 % [-0.17; +0.12]; 06-11 +0.37 % [+0.17; +0.61]; 12-17 +0.27 % [+0.06; +0.53]; 18-23 -0.02 % [-0.14; +0.09].
- Por tipo de dia do alvo: dia útil +0.07 % [-0.06; +0.21]; fim de semana +0.34 % [+0.17; +0.53].
- Por tercil de `plan_sin_dia`: baixo +0.08 % [-0.08; +0.25] (217 d); médio +0.02 % [-0.14; +0.21] (214 d); alto +0.33 % [+0.12; +0.55] (214 d); sem plano +0.44 % [+0.40; +0.48] (2 d).
- Cobertura do intervalo de 80 % (geral e por bloco de 6 h): P [0.799, 0.79, 0.794, 0.807, 0.806], V [0.8, 0.791, 0.796, 0.808, 0.805]; P(y ≤ q50): P [0.523, 0.477, 0.529, 0.555, 0.533], V [0.524, 0.478, 0.529, 0.554, 0.534]; largura média: P 43.28, V 43.12.
- Importância (ganho) das 4 colunas no último ajuste (2026-10-01, 34 features): total 7.2 %; plan_ret_h 1.2 % (posição 16), plan_sin_h 4.0 % (posição 5), plan_sin_dia 0.9 % (posição 22), plan_ser_dia 1.1 % (posição 17).
- Dias sem plano de D: 2 de 647 na janela (2025-02-14, 2025-03-26); no treino, 209 antes do primeiro arquivo do consolidado (2024-10-01) e 0 depois dele. Fração de linhas da janela com cada coluna NaN: plan_ret_h 1.1 %, plan_sin_h 0.3 %, plan_sin_dia 0.3 %, plan_ser_dia 0.3 %.
- Contra a referência forte R (H57): P CRPS +6.66 % [+4.71; +8.48], RMSE +9.65 % [+7.37; +12.09]; V CRPS +6.79 % [+4.82; +8.62], RMSE +9.79 % [+7.52; +12.23].

### Malhadinha

- Itens do G81: 1_crps não, 2_rmse não, 3_years sim, 4_placebo não, 5_cover sim, 6_equality sim. Horas pontuadas 15438 em 647 dias (2025-01-01..2026-10-12), as mesmas nos três braços.
- Igualdade: maior |Δq50| de P contra o cache = 0.00e+00 (0 linhas faltantes).
- Recorte 2026-01-01..2026-10-12 (item 6): CRPS +0.24 % [+0.04; +0.43], RMSE +0.21 % [+0.03; +0.41] (282 dias).
- Placebo Vp contra P: CRPS +0.11 % [+0.01; +0.21], RMSE +0.09 % [-0.01; +0.18]. V contra Vp: RMSE +0.01 % [-0.17; +0.19].
- Ganho de CRPS de V contra P por bloco de 6 h-alvo: 00-05 -0.00 % [-0.19; +0.21]; 06-11 +0.28 % [-0.01; +0.58]; 12-17 +0.15 % [-0.11; +0.41]; 18-23 +0.04 % [-0.13; +0.21].
- Por tipo de dia do alvo: dia útil +0.03 % [-0.15; +0.20]; fim de semana +0.35 % [+0.14; +0.54].
- Por tercil de `plan_sin_dia`: baixo +0.08 % [-0.17; +0.32] (217 d); médio -0.02 % [-0.26; +0.19] (214 d); alto +0.30 % [+0.03; +0.58] (214 d); sem plano -0.23 % [-0.47; +0.23] (2 d).
- Cobertura do intervalo de 80 % (geral e por bloco de 6 h): P [0.807, 0.81, 0.796, 0.813, 0.809], V [0.807, 0.809, 0.796, 0.813, 0.809]; P(y ≤ q50): P [0.534, 0.461, 0.59, 0.579, 0.505], V [0.535, 0.465, 0.59, 0.582, 0.505]; largura média: P 11.57, V 11.59.
- Importância (ganho) das 4 colunas no último ajuste (2026-10-01, 34 features): total 7.8 %; plan_ret_h 0.6 % (posição 23), plan_sin_h 5.3 % (posição 7), plan_sin_dia 1.3 % (posição 14), plan_ser_dia 0.6 % (posição 25).
- Dias sem plano de D: 2 de 647 na janela (2025-02-14, 2025-03-26); no treino, 209 antes do primeiro arquivo do consolidado (2024-10-01) e 0 depois dele. Fração de linhas da janela com cada coluna NaN: plan_ret_h 2.4 %, plan_sin_h 0.3 %, plan_sin_dia 0.3 %, plan_ser_dia 0.3 %.
- Contra a referência forte R (H57): P CRPS +8.27 % [+5.96; +10.50], RMSE +12.66 % [+9.52; +15.30]; V CRPS +8.38 % [+6.11; +10.60], RMSE +12.74 % [+9.65; +15.36].

### NE eólica

- Itens do G81: 1_crps sim, 2_rmse sim, 3_years sim, 4_placebo sim, 5_cover sim, 6_equality sim. Horas pontuadas 15414 em 646 dias (2025-01-01..2026-10-11), as mesmas nos três braços.
- Igualdade: maior |Δq50| de P contra o cache = 0.00e+00 (0 linhas faltantes).
- Recorte 2026-01-01..2026-10-12 (item 6): CRPS +1.95 % [+0.55; +3.25], RMSE +3.70 % [+2.20; +5.36] (281 dias).
- Placebo Vp contra P: CRPS +0.89 % [-0.21; +2.02], RMSE +2.35 % [+1.27; +3.49]. V contra Vp: RMSE +1.64 % [+0.37; +2.90].
- Ganho de CRPS de V contra P por bloco de 6 h-alvo: 00-05 +1.38 % [-0.48; +3.35]; 06-11 +4.98 % [+3.14; +6.83]; 12-17 +2.18 % [+0.86; +3.57]; 18-23 +1.61 % [-0.00; +3.40].
- Por tipo de dia do alvo: dia útil +2.13 % [+0.75; +3.67]; fim de semana +3.65 % [+1.55; +5.62].
- Por tercil de `plan_sin_dia`: baixo +1.03 % [-0.26; +2.39] (216 d); médio +2.35 % [+1.08; +3.67] (214 d); alto +4.31 % [+1.53; +6.91] (214 d); sem plano +18.91 % [+17.94; +20.32] (2 d).
- Cobertura do intervalo de 80 % (geral e por bloco de 6 h): P [0.803, 0.805, 0.801, 0.8, 0.805], V [0.803, 0.806, 0.801, 0.801, 0.804]; P(y ≤ q50): P [0.614, 0.511, 0.717, 0.682, 0.545], V [0.593, 0.497, 0.687, 0.663, 0.526]; largura média: P 5032.35, V 4985.54.
- Importância (ganho) das 4 colunas no último ajuste (2026-10-01, 64 features): total 4.6 %; plan_ret_h 0.8 % (posição 28), plan_sin_h 1.2 % (posição 21), plan_sin_dia 1.5 % (posição 17), plan_ser_dia 1.1 % (posição 22).
- Dias sem plano de D: 2 de 646 na janela (2025-02-14, 2025-03-26); no treino, 209 antes do primeiro arquivo do consolidado (2024-10-01) e 0 depois dele. Fração de linhas da janela com cada coluna NaN: plan_ret_h 0.3 %, plan_sin_h 0.3 %, plan_sin_dia 0.3 %, plan_ser_dia 0.3 %.
- Contra a referência forte R (H57): não há R em cache desta série; fica sem número.

### NE solar

- Itens do G81: 1_crps não, 2_rmse não, 3_years não, 4_placebo não, 5_cover sim, 6_equality sim. Horas pontuadas 7738 em 646 dias (2025-01-01..2026-10-11), as mesmas nos três braços.
- Igualdade: maior |Δq50| de P contra o cache = 0.00e+00 (0 linhas faltantes).
- Recorte 2026-01-01..2026-10-12 (item 6): CRPS +2.54 % [+1.16; +4.11], RMSE +3.25 % [+1.64; +5.14] (281 dias).
- Placebo Vp contra P: CRPS -0.19 % [-1.00; +0.72], RMSE -0.32 % [-1.24; +0.68]. V contra Vp: RMSE +1.18 % [-0.40; +2.64].
- Ganho de CRPS de V contra P por bloco de 6 h-alvo: 00-05 +11.08 % [+3.92; +17.54]; 06-11 +0.39 % [-1.05; +1.86]; 12-17 +0.13 % [-1.22; +1.47]; 18-23 +nan % [+nan; +nan].
- Por tipo de dia do alvo: dia útil -0.41 % [-1.63; +0.64]; fim de semana +1.82 % [-1.25; +4.94].
- Por tercil de `plan_sin_dia`: baixo +0.01 % [-1.52; +2.00] (216 d); médio +1.67 % [+0.02; +3.40] (215 d); alto -0.96 % [-4.61; +1.70] (213 d); sem plano +19.85 % [+2.19; +29.67] (2 d).
- Cobertura do intervalo de 80 % (geral e por bloco de 6 h): P [0.8, 0.862, 0.8, 0.798, nan], V [0.799, 0.821, 0.799, 0.798, nan]; P(y ≤ q50): P [0.487, 0.382, 0.48, 0.498, nan], V [0.476, 0.398, 0.474, 0.481, nan]; largura média: P 2244.21, V 2245.42.
- Importância (ganho) das 4 colunas no último ajuste (2026-10-01, 64 features): total 0.6 %; plan_ret_h 0.1 % (posição 33), plan_sin_h 0.2 % (posição 21), plan_sin_dia 0.1 % (posição 27), plan_ser_dia 0.2 % (posição 19).
- Dias sem plano de D: 2 de 646 na janela (2025-02-14, 2025-03-26); no treino, 209 antes do primeiro arquivo do consolidado (2024-10-01) e 0 depois dele. Fração de linhas da janela com cada coluna NaN: plan_ret_h 48.0 %, plan_sin_h 0.3 %, plan_sin_dia 0.3 %, plan_ser_dia 0.3 %.
- Contra a referência forte R (H57): não há R em cache desta série; fica sem número.

### O que isto decide

Só se a sombra `plan_cut_state` é declarada (H81b) nas séries em que o G81 vale; a Malhadinha é controle e a sua rejeição retira só ela. A medida de paridade entre o consolidado e a cópia ao vivo (`--stage parity`) é gravada à parte e lida junto com o veredito. Nada aqui promove, e nenhuma declaração foi feita.

## Desvio do pré-registro

Escrito em 2026-10-22, **antes** de qualquer número do portão (nenhum modelo com as quatro colunas foi ajustado em dado real; nenhum CRPS, RMSE, cobertura, ganho de V ou importância foi calculado; a única leitura de dado real foi estrutural: o formato dos 746 arquivos do consolidado, a carga dos quadros de produção e a contagem de pontos do mapeamento), num commit sozinho. A seção "## Pré-registro" não muda (sha256 `8d996c125715…720d0`). São leituras que o texto deixou ao código, ou que ele torna ambíguas; nenhuma muda o método, as colunas, os braços, as métricas ou o portão.

1. **Conteúdo da cópia ao vivo.** O arquivo de `data/ons_forecast/` é largo (`prev_01..prog_48`) e não tem a coluna `dat_programacao`; o arquivador a conferiu ao gravar (`to_wide`). O teste 1 vale ali pelo cabeçalho `source` do arquivo, que tem de nomear `PROGRAMACAO_X_PREVISAO_AAAA_MM_DD` do dia D; o nome do arquivo sozinho não basta, e cabeçalho de outro dia dá NaN. No consolidado, vale a coluna: toda linha com `dat_programacao` = D.
2. **Linhas sem patamar.** Linha com `num_patamar` ausente ou fora de 1..48 não tem lugar na grade e é descartada (há uma, no arquivo de 2026-06-30 do consolidado). Nenhum arquivo do consolidado repete o par (ponto, patamar), e todos têm `dat_programacao` igual ao dia do nome.
3. **"Falta um dos patamares da hora".** Na coluna a, é a série não ter nenhum par válido (os dois lados presentes) em um dos dois patamares da hora; um ponto da série sem a linha de um patamar só sai das somas. Na coluna b a regra é a mesma sobre os pontos do SIN (NaN também quando um dos dois patamares não tem par válido, além do caso registrado Σprev = 0). Arquivos incompletos entram assim, com somas parciais: no consolidado, 2025-11-03 (360 de 550 pontos com menos de 48 patamares), 2026-04-15 (78 de 561), 2026-06-30 (249 de 562) e 2026-09-03 (210 de 601), e três arquivos com um par vazio.
4. **Limiar de 1 %.** Lido ao pé da letra: Σprev da hora é a soma dos valores em MW dos dois patamares e dos pontos da série (não MWh), comparada a 0,01 × a capacidade em MW. A capacidade é `capacity_mw` nas usinas e, no NE, a coluna `scale` do quadro de produção no dia de emissão; capacidade ausente dá NaN.
5. **Pontos do NE.** Os do mapeamento congelado com `sub = NE` e `tip` igual à tecnologia (213 de eólica, 105 de solar), com o sha256 do arquivo conferido antes da leitura.
6. **Placebo Vp.** `sol_twostage.placebo_days` (a mecânica de `plants_obs_wind.placebo`: um gerador, semente 0, meses em ordem, uma permutação para as 4 colunas e as 24 horas), sobre todos os dias de emissão do quadro de produção de cada série, no treino e na previsão. Os quadros diferem entre séries (o do NE começa antes, o das usinas em 2024-03), então a permutação de uma série não é a da outra; os meses sem arquivo (antes de 2024-10-01) são NaN dos dois lados. A hora de um dia doador ausente do quadro fica NaN.
7. **Igualdade com o cache.** O registro diz |Δq50| máx. 0; a tolerância é exatamente 0 (`EQ_TOL = 0.0`), contra o cache `b_mnwp` do NE e contra os caches `b_adv` e `calib_seed` das usinas (a H75 aceitava 1e-6). O estágio `describe` confere também P contra `operational_d1.walk_forward` (NE) e `plants_d1.plant_walk_forward` (usinas) com `assert_frame_equal(check_exact=True)`.
8. **Receita das usinas e do NE.** Usinas: V = `plants_d1.plant_walk_forward` com as 4 colunas entre as features, o viés de produção, a mistura com os membros em cache (que não leem as colunas, como na H75), o calibrador e o recorte [0, `capacity_mw`]. NE: `operational_d1.walk_forward` com as 4 colunas, a entrega de produção (calibrador da tecnologia) e o recorte [0, capacidade SIGA do dia de emissão]. Mesmas linhas em todos os braços (realizado, q50 e grade densa finitos); na solar do NE só as horas com `clearsky_ghi > 0`; nas usinas sem as horas de parada de `config/outages.toml`, como na H75.
9. **Cálculo dos IC.** CRPS completo com `night_blend.crps_block_skill` e RMSE do q50 com `models.d1.block_bootstrap_skill`: a mesma reamostragem (bloco móvel de 7 dias, 1000 sorteios, semente 0), como na H75, na H77 e na H78.
10. **Descritivas.** Dia útil e fim de semana pelo dia-alvo (sábado e domingo; feriados não são separados); blocos de 6 h pela hora-alvo; tercis de `plan_sin_dia` sobre as horas pontuadas, com as horas sem plano num grupo à parte; importância = soma do ganho dos três boosters quantílicos no ajuste do último mês.
11. **Teste 5 sem log de sombra.** A H81a não tem sombra nem log. "A produção fica intacta" vira: P igual à produção bit a bit e nenhum insumo alterado (como na H78, item 6). O teste 2 cobre a cópia ao vivo pelas colunas lidas dela, que é o único uso dela na H81a; os quantis de V usam o consolidado.
12. **Paridade (`--stage parity`).** Descritiva, sem limiar: nas 4 séries, para cada coluna, a diferença média absoluta, o desvio máximo e a fração de dias com alguma diferença entre o consolidado e a cópia ao vivo (coluna NaN de um lado só conta como diferença); nas usinas, o plano horário (prev e prog) da cópia ao vivo contra `load_forecast_cache`, a hora sendo a média dos dois patamares. No NE, para dias da cópia ao vivo além do quadro de produção, a capacidade é o último `scale` conhecido. Reporta o número de dias de sobreposição e se chega a 30.

## Paridade: consolidado contra cópia ao vivo

Gerado por `scripts/experiments/plan_cut_state.py --stage parity` em 2026-11-23 15:31 BRT. Descritiva e sem limiar (item 12 do desvio): não decide nada e é lida junto com o veredito. 37 dias de sobreposição (2026-10-18..2026-11-23); chega a 30: sim. Arquivos válidos: consolidado 37, cópia ao vivo 37. O sha256 de cada insumo (os arquivos do plano dos dois lados, o código, o mapeamento e os caches das usinas) está em `docs/results/plan_cut_state_parity.json`.

Sensibilidade fora do registro, pedida em 2026-11-23: as colunas "sem" (34 dias) tiram os dias de emissão 2026-11-14, 2026-11-15, 2026-11-16, que leram o realizado parcial do ONS de 2026-11-13..15 (correção c35f50b4). O arquivo do plano é outro arquivo; elas só mostram se a paridade depende desses dias.

Consolidado contra cópia ao vivo, por série e coluna. Dias com diferença: fração dos dias com alguma hora diferente ou com NaN de um lado só.

| série | coluna | dif. média abs. | desvio máx. | dias com diferença | horas NaN de um lado | sem: dif. média abs. | sem: desvio máx. | sem: dias com diferença |
|---|---|---|---|---|---|---|---|---|
| Cacimbas | plan_ret_h | 0 | 0 | 0.0 % | 0 | 0 | 0 | 0.0 % |
| Cacimbas | plan_sin_h | 0 | 0 | 0.0 % | 0 | 0 | 0 | 0.0 % |
| Cacimbas | plan_sin_dia | 0 | 0 | 0.0 % | 0 | 0 | 0 | 0.0 % |
| Cacimbas | plan_ser_dia | 0 | 0 | 0.0 % | 0 | 0 | 0 | 0.0 % |
| Malhadinha | plan_ret_h | 0 | 0 | 0.0 % | 0 | 0 | 0 | 0.0 % |
| Malhadinha | plan_sin_h | 0 | 0 | 0.0 % | 0 | 0 | 0 | 0.0 % |
| Malhadinha | plan_sin_dia | 0 | 0 | 0.0 % | 0 | 0 | 0 | 0.0 % |
| Malhadinha | plan_ser_dia | 0 | 0 | 0.0 % | 0 | 0 | 0 | 0.0 % |
| NE eólica | plan_ret_h | 0 | 0 | 0.0 % | 0 | 0 | 0 | 0.0 % |
| NE eólica | plan_sin_h | 0 | 0 | 0.0 % | 0 | 0 | 0 | 0.0 % |
| NE eólica | plan_sin_dia | 0 | 0 | 0.0 % | 0 | 0 | 0 | 0.0 % |
| NE eólica | plan_ser_dia | 0 | 0 | 0.0 % | 0 | 0 | 0 | 0.0 % |
| NE solar | plan_ret_h | 0 | 0 | 0.0 % | 0 | 0 | 0 | 0.0 % |
| NE solar | plan_sin_h | 0 | 0 | 0.0 % | 0 | 0 | 0 | 0.0 % |
| NE solar | plan_sin_dia | 0 | 0 | 0.0 % | 0 | 0 | 0 | 0.0 % |
| NE solar | plan_ser_dia | 0 | 0 | 0.0 % | 0 | 0 | 0 | 0.0 % |

Plano horário das usinas: cópia ao vivo contra `load_forecast_cache` (a hora é a média dos dois patamares), em MW.

| usina | plano | horas | dif. média abs. | desvio máx. | horas com diferença | sem: horas | sem: dif. média abs. | sem: desvio máx. |
|---|---|---|---|---|---|---|---|---|
| Cacimbas | prev | 864 | 0 | 0 | 0.0 % | 792 | 0 | 0 |
| Cacimbas | prog | 864 | 0 | 0 | 0.0 % | 792 | 0 | 0 |
| Malhadinha | prev | 864 | 0 | 0 | 0.0 % | 792 | 0 | 0 |
| Malhadinha | prog | 864 | 0 | 0 | 0.0 % | 792 | 0 | 0 |

## Declaração da sombra (2026-11-23)

**Estado.** Declarada em 2026-11-23, por commit à parte, depois do G81 (gravado na seção "Resultado") e da medida de paridade com pelo menos 30 dias (seção "Paridade", commit `2ff8b9b7`: 37 dias, 2026-10-18..2026-11-23, diferença zero nas 4 colunas das 4 séries). Só na **NE eólica**, a única série em que o G81 valeu; Cacimbas, Malhadinha e NE solar ficam descritivas e nada é emitido nelas. Decisões do autor em 2026-11-23, citadas literalmente: sobre a família, "Confirmo m = 15 (Recommended)"; sobre o passo de refit em `.github/workflows/refit-monthly.yml`, "Sim, cobre (Recommended)". O histórico congelado mais as cópias ao vivo depois dele (abaixo) e o `start` 2026-11-25 foram aceitos pelo autor na mesma data.

**O que o registro decidiu, e é seguido.**

- `config/shadow.toml`: `name = "plan_cut_state"`, `scope = "ne"`, `techs = ["eol"]`, `primary = "crps"`, **`family = true`**, sem `versus` (a incumbente é a produção), `status = "active"`, **`start = "2026-11-25"`**.
- **Família de Holm.** Pela regra da "Família de Holm" deste registro, a NE eólica venceu P no recorte 2026-01-01..2026-10-12 com IC 95 % de bloco de 7 dias > 0 em CRPS completo (+1,95 % [+0,55; +3,25]) e em RMSE do q50 (+3,70 % [+2,20; +5,36]): a célula entra na família de promoção. O registro escrevia "m = 11 + o nº de células"; a família tinha m = 14 na data da declaração (as células declaradas depois do registro, `sol_per_nwp` e `ne_c9_a_blend`), e passa a **m = 15**, contado pelo placar sobre `config/shadow.toml` (`tests/scripts/test_shadow_plan_cut.py::test_the_holm_family_computed_from_the_registry_is_fifteen`), nunca à mão.
- **Receita = braço V da H81a:** a receita de produção da eólica do NE (GFS + IFS + ICON, `models.d1._PARAMS` sem ajuste, a grade de quantis, o refit mensal, o início de treino 2024-03-01) mais as 4 colunas `plan_ret_h`, `plan_sin_h`, `plan_sin_dia` e `plan_ser_dia` **só entre as features do LightGBM**, calculadas pelo próprio `plan_cut_state.plan_columns` (importado, não reescrito), com os 213 pontos NE de eólica do mapeamento congelado (`ne_codes("eol")`, sha256 conferido) e o `scale` do quadro de emissão de D como capacidade do limiar de 1 %; o calibrador de produção (`mondrian_median_aci`) sobre a semente walk-forward do braço V mais os logs próprios; o recorte em [0, capacidade].
- **Dado ao vivo:** só a cópia `data/ons_forecast/<D>.csv.xz` do dia D, como ela está na emissão (`plan_cut_state.read_plan(D, "live")`: o cabeçalho `source` tem de nomear `PROGRAMACAO_X_PREVISAO_<D>`, item 1 do desvio). A emissão é a das 13:00, junto com a produção (`forecast_daily` → `shadow.emit`), porque a cópia de D é gravada por volta de 20:30 de D−1; nenhum passo novo no `forecast-daily.yml`. Sem a cópia, ou com o cabeçalho de outro dia, as 4 colunas ficam NaN, a variante **é emitida** e o dia conta; nunca se preenche depois, nunca se usa outro dia nem o plano de D+1. A reemissão lê as 4 colunas do próprio log (nunca o arquivo, que pode chegar ou mudar depois), e a variante nunca é feita por backfill.
- **Log** write-once em `data/forecasts/shadow/plan_cut_state/D+1_<D>.parquet`: as colunas de produção (com `issued_at`, o relógio da emissão de produção), `variant`, as 4 colunas e a identificação do arquivo ao vivo: `plan_status` (`ok`, `missing`, `unreadable` ou `other_day`), `plan_day` (o dia da programação que o cabeçalho nomeia), `plan_source`, `plan_last_modified`, `plan_sha256` (o sha256 do arquivo servido pelo ONS, do cabeçalho do arquivador) e `plan_file_sha256` (o sha256 da cópia lida); sem arquivo, os cinco últimos ficam "" e o status é `missing`; com um arquivo que existe mas não se lê (não é xz, termina antes do fim ou não é a tabela do arquivador), as 4 colunas ficam NaN, o status é `unreadable`, só `plan_file_sha256` é preenchido e a variante é emitida: é o "sem ela" do pré-registro ("Dado ao vivo"), e o dia é contado.
- **Isolamento:** a falha da sombra é um `::warning::` dentro do `shadow.emit` e nunca muda o log nem a saída da produção (o teste de isolamento compara a produção com e sem a variante no registro, bit a bit).

### Histórico de treino das 4 colunas

Os runners não têm `data/raw`. O histórico é um arquivo commitado uma vez: **`data/operational/plan_cut_state/ne_eol_cols.parquet`**, sha256 **`d402ac472032fda876f10c3571779a0c7c4ad79b6c519c4883a428938d842c44`**, congelado, escrito por `scripts/train_shadow.py --build-plan-history` (o `plan_columns(..., "hist")` do consolidado local de `data/raw/ons_programacao/xprev/`, 746 arquivos, com o `scale` de cada dia de emissão pela regra da coluna do quadro, `shadow._scale`). Cobre os dias de emissão 2024-10-01..2026-10-18 (748 dias, 17 952 linhas; 2025-02-14 e 2025-03-26 sem arquivo, NaN, como na H81a). Conferido contra as colunas gravadas pela própria H81a (`data/processed/plan_cut_state/cols_ne_eol.parquet`): nos 738 dias em comum (17 712 linhas) as 4 colunas são **iguais bit a bit** (diferença máxima 0, nenhum NaN de um lado só).

Depois do último dia do arquivo, no refit, cada dia de emissão vem da cópia ao vivo `data/ons_forecast/<D>.csv.xz` pelo mesmo `plan_columns(..., "live")`, com o `scale` do quadro do refit; dia sem cópia fica NaN. É uma leitura que o registro deixa ao código ("O treino usa o histórico consolidado"): o precedente é o da `ne_ens` (arquivo congelado mais o que existe depois dele), e a paridade de 37 dias (`2ff8b9b7`) mediu diferença zero entre as duas fontes no período em que ambas existem.

### Leituras que o registro deixa ao código, fixadas aqui antes de qualquer emissão

1. **Nome e escopo:** uma declaração só (`scope = "ne"`, `techs = ["eol"]`), log em `data/forecasts/shadow/plan_cut_state/`; nenhuma declaração `plants`.
2. **Formato do log:** as colunas e a ordem acima (`shadow.PLAN_LOG_COLS`).
3. **Capacidade do limiar de 1 % na emissão:** o `scale` do quadro de emissão de D (um valor por dia; quadro com mais de um valor não emite).
4. **Start:** o registro diz "o dia seguinte ao commit que declara"; o commit é de 2026-11-23 e o push do integrador de 2026-11-24, e a regra do `config/shadow.toml` pede um `start` no dia do merge ou depois: `start` 2026-11-25.
5. **Semente:** o walk-forward do braço V (`data/processed/plan_cut_state/arm_ne_eol_V.parquet`, dias de emissão 2024-10-01..2026-10-11) cortado antes do `start`, no formato `HISTORY_COLS`, escrito uma vez (`eol_plan_seed.parquet`). Ele termina em 2026-10-11: o histórico do calibrador tem um buraco de 2026-10-12 a 2026-11-24 até os logs próprios começarem (na `ne_ens`, o buraco era de 2026-10-12 a 10-22).
6. **Cópia que chega depois da emissão:** nunca entra no log daquele dia (a reemissão lê o log), mas entra no treino dos meses seguintes pelas cópias ao vivo; a diferença de vintage entre treino e emissão faz parte do que o prospectivo mede, como o registro declara.
7. **Critério de abandono 1 (dados):** os dias sem a cópia ao vivo de D na emissão são os dias com `plan_status` diferente de `ok` no log; o digest semanal ainda não aplica as regras desta hipótese (pendente).
8. **Artefato:** `data/operational/models/shadow/eol_plan.json.gz` (variante `plan_cut_state` de `scripts/train_shadow.py`), pelo portão de promoção de produção (`operational_d1.refit_artifact`) quando já houver um ativo, como a `ne_ens`; refit mensal no passo próprio do `refit-monthly.yml` (`Refit shadow plan_cut_state`, `continue-on-error`, descarte só de `*eol_plan*`, alerta).
9. **O primeiro artefato é do mês 2026-10** (`trained_through` 2026-09-30 23:00), não de 2026-11. Os caches de NWP locais (`data/raw/open_meteo/`, GFS, IFS e ICON) terminam em 2026-10-24, e o Mac não busca no Open-Meteo (a cota é a dos runners); um mês 2026-11 treinado aqui perderia as linhas de 2026-10-23..10-31 para o filtro de buracos, um treino diferente do que o CI faria. O mês 2026-10 tem todas as linhas de que precisa. É o precedente da `ne_ens` (artefato de 2026-10 treinado no Mac em 2026-10-22, o de 2026-11 pelo refit do CI). `check_model_age` aceita esse artefato de 2026-11-25 a 2026-11-30, com o aviso de refit atrasado em cada emissão; o refit do CI em 2026-12-01 o substitui. O treino corta a geração do ONS em `obs_cutoff(mês)` (o filtro de buracos contaria as linhas observadas depois do fim do cache, que nenhum ajuste usa): as linhas do ajuste não mudam, o que foi conferido refazendo assim o `eol_ens` de 2026-10 (o `train_data_sha256` sai igual ao do artefato de 2026-10-22, train_data_sha256 `0b0ed638…`; só os boosters mudam, pela versão do LightGBM, 4.6.0 → 4.7.0, a de `constraints.txt` hoje). Nos dias 2026-11-25..30 a sombra roda com um modelo um mês mais velho que o da produção, o que é declarado.

### Conferências antes da declaração

Tudo offline (`NEML_NWP_OFFLINE=1`, `HF_HUB_OFFLINE=1`), `OMP_NUM_THREADS=1`.

1. **Testes** (`tests/scripts/test_shadow_plan_cut.py`, 22, vistos vermelhos antes do código, 20 falhas, e verdes depois): a emissão junto com a produção, com as 4 colunas do `plan_columns` do estudo e a identificação do arquivo; o log write-once; o envenenamento do futuro com tolerância zero (todo plano de programação ≥ D+1, o realizado depois do corte e todo NWP válido depois de D+2 00:00, o rótulo seguinte da hora-alvo 23) não muda nada, e envenenar o plano de D muda as colunas e os quantis; um controle vermelho permanente (o leitor que toma o plano de D+1) é apanhado; sem a cópia de D, ou com o cabeçalho de outro dia, as 4 colunas ficam NaN e a variante é emitida; uma cópia que chega depois da emissão nunca é usada para ela; uma exceção na leitura, no emissor ou um arquivo ilegível não mudam a produção; a reemissão a partir do snapshot e do log é bit a bit, mesmo com o arquivo mudado depois, e um log adulterado a reprova; nunca há backfill; o arquivo congelado é o `plan_columns` do consolidado, escrito uma vez; o quadro de treino é o arquivo congelado e depois as cópias ao vivo; o artefato de um mês reproduz o ajuste do braço V (`fit_month_model`, diferença 0); a semente é cortada antes do `start`; o registro e m = 15; o passo do refit.
2. **Mutante:** com o leitor ao vivo trocado para o arquivo de D+1 (`plan_columns([D + 1 dia], ...)` em `shadow.plan_input`), o teste de envenenamento falha (q10 diferente em 100 % das horas); o código voltou ao original.
3. **O artefato de 2026-10** (commit seguinte ao da declaração, treinado pelo código dela: `git_sha` `914a53ec`, o id da declaração antes do rebase sobre a main de 2026-11-23; refeito no id novo da declaração, o artefato sai igual nos boosters, nas features, nos quantis e em todo o meta, salvo `git_sha` e `created_at`, e `tests/experiments/test_train_cut.py` confere o mesmo em qualquer commit da main). `eol_plan`, sha256 `70e89ad42f3f7b0e82aece0a4fadbf132a09f0c4ff381f9b85a223548de0da50`, mês 2026-10, `trained_through` 2026-09-30 23:00, LightGBM 4.7.0, 64 features (as 60 de produção e as 4 do plano), `train_data_sha256` `d6859e1d048961bf…`, 22 343 linhas no ajuste (289 linhas com buraco de NWP descartadas pelo filtro de produção). Comando: `scripts/train_shadow.py --variant plan_cut_state --month 2026-10-01` com a geração cortada em `obs_cutoff(2026-10-01)` (`scripts/experiments/train_cut.py`, o invólucro do item 9 das leituras, no repo desde 2026-11-23; `tests/experiments/test_train_cut.py` refaz o artefato com ele e confere `train_data_sha256`, `features_sha256` e `trained_through` (vermelho com o invólucro sem o corte: o filtro de buracos recusa, 3,8 % > 3 %)), `NEML_NWP_OFFLINE=1`, 5,2 s de parede, pico de 0,49 GB. **Determinismo contra um treino anterior:** um treino de antes do commit (mesmo código, `git_sha` da árvore antiga, descartado) deu os mesmos boosters e o mesmo `train_data_sha256`. **É o ajuste de outubro do braço V:** a importância (ganho, somado nos três quantis) das 4 colunas é a que a H81a registrou para o ajuste de 2026-10-01 (seção "Resultado"): total 4,6 %; `plan_ret_h` 0,8 % (posição 28), `plan_sin_h` 1,2 % (21), `plan_sin_dia` 1,5 % (17), `plan_ser_dia` 1,1 % (22). **Semente:** igual ao braço V (`arm_ne_eol_V.parquet`, colunas `HISTORY_COLS`), 17 622 linhas, dias de emissão até 2026-10-11.
4. **Custo da emissão.** Medido refazendo a emissão de 2026-11-22 a partir do snapshot dela e da cópia ao vivo de 2026-11-22 (`plan_status = ok`), três vezes, `nice -n 15`, carga média de 4,7 a 5,0: a sombra soma **0,56 a 0,61 s** à passada das 13:00 (leitura do plano, quadro, previsão e calibrador), com pico de memória do processo inteiro (a reemissão de produção incluída) de 0,31 a 0,32 GB. Nesse dia, ao meio-dia (`plan_sin_h` 0,64, `plan_ret_h` 0,37), o q50 da sombra foi 7026 MW; é só a conferência de que a emissão roda, não uma métrica. A reemissão de produção fora do runner não é bit a bit (o 1 ulp do `clearsky_ghi` já conhecido), o que só afeta esta medida.
5. **Arquivo ao vivo ilegível (2026-11-23, na revisão da integradora):** o pré-registro diz "Sem ela, as colunas ficam NaN naquele dia e o dia é contado"; a declaração tratava o arquivo ilegível como falha da sombra (não emitia), o que contrariava esse texto. `shadow.plan_input` passou a tratá-lo como sem cópia: NaN, `plan_status = unreadable`, emitida. Teste: o caso de "sem a cópia de D" ganhou o arquivo que não é xz e o xz cortado (vermelhos antes, 2 falhas, `LZMAError` e `EOFError`, e verdes depois); o caso "ilegível" saiu do teste de isolamento, que segue com a exceção na leitura e no emissor. 23 testes no arquivo.

### Decisões em aberto para o autor

- **Buraco do calibrador** de 2026-10-12 a 2026-11-24 (item 5 das leituras): a alternativa é estender a semente com o walk-forward do braço V até 2026-11-24 (arquivo congelado e cópias ao vivo), o que a declaração não fez. O pré-registro fixa a janela de aquecimento de produção, mas não diz como preencher esse buraco.
- **Artefato de 2026-10 até o refit de dezembro** (item 9 das leituras): a alternativa é disparar o `refit-monthly.yml` (o CI tem os caches de NWP de outubro) antes de 2026-11-25, para a sombra começar com um artefato de 2026-11 como a produção; é uma ação no CI, decisão do autor ou do integrador. A integradora (a 67) não leva ao autor agora e recomenda não disparar: o artefato de 2026-10, com o aviso declarado do `check_model_age`, vale até o refit de 2026-12-01.
- **Site e digest (resolvida):** a variante entrou em `SHADOWS_BARRED` de `src/api/results_view.py` (a linha 152 deste documento barra o site) e em `VARIANT_DOC` de `scripts/weekly_digest.py` no commit da integradora (a 67), com a edição autorizada pelo autor em 2026-11-23: "Autorizo (Recommended)". As regras de abandono desta hipótese ainda não estão no digest, como as da `ne_ens`.
