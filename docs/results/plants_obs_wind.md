# Vento medido pelo ONS nas usinas como informação da D+1 (H75, sombra `plants_obs`)

## Pré-registro

Escrito em 2026-10-21 **antes** de qualquer código e de qualquer número desta hipótese. Nenhuma feature, acurácia, CRPS, cobertura, correlação ou erro do NWP contra o vento verificado foi calculado antes do congelamento do texto desta seção, e nenhum campo de vento do arquivo do ONS foi aberto para análise. Até onde o repositório registra, `val_ventoverificado`, `flg_dadoventoinvalido` e `val_geracaoestimada` não são usados em nenhum lugar: só as colunas de corte do mesmo arquivo entram hoje (`src/data/cut_features.py`, `data.sources.ons_curtailment`). Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo (`scripts/shadow.py scoreboard`), com n ≥ 90 dias de emissão por usina. Este documento entra num commit **sozinho** (item 7), antes do código.

O estudo tem duas partes, registradas juntas aqui: **H75a**, retrospectiva e de desenvolvimento, que só decide se a variante vira sombra; e **H75b**, prospectiva, a única com poder de veredito.

### Origem da hipótese, e o que ela já viu

A ideia nasceu de uma pesquisa de 2026-10-21 sobre os conjuntos de dados abertos do ONS, **sem nenhuma medição**: a leitura do dicionário e do cabeçalho de `restricao_coff_eolica_detail` mostrou que o arquivo, por usina e por meia hora desde 2021-10, traz `val_ventoverificado` (m/s, da supervisão do agente, isto é, do SCADA da usina), `flg_dadoventoinvalido`, `val_geracaoestimada` e `val_geracaoverificada`, e que ele sai por volta das 12:07 BRT de D com as meias horas até D−1 23:30. É, portanto, uma **observação local de vento** disponível antes da emissão das 13h, coisa que o modelo das usinas não tem: hoje ele vê o vento só pelo NWP (GFS, IFS e ICON a 100 m na coordenada da usina).

O que já foi testado perto disto, e que esta hipótese **não repete**:

- **H16 e H17** (`potential_target.md`): o alvo de geração potencial e a variante (d), o modelo atual com colunas de **estado do corte** (`cut_last`, `cut_mean_24h`, `cut_mean_7d`, …), defasagem 1 e 2. A (d) passou de leve no GFS sozinho, com o placebo já dando +0,8 % na Cacimbas e o IC de 2026 cobrindo 0; a defasagem 2 não se sustentou no multi-NWP. A razão `geracaoestimada / geracaoverificada` abaixo é **quase a mesma informação** que o estado do corte: por isso ela entra num braço separado e o efeito do vento é lido sem ela (braço Vw).
- **H33** (`advanced_d1.md`): vizinhança espacial, direção, cisalhamento, densidade, lags, discordância entre NWPs e corte do ONS, na validação de 2024; nenhum grupo entrou, e diferenças de ±1 % ali eram ruído de ajuste. Nenhum grupo da H33 usou vento **medido** na usina. O limiar de 2 % abaixo vem dessa lição.
- **H36** (`advanced_d1.md`, produção via H37): a correção adaptativa do viés recente do **modelo** (q50 contra o realizado). O erro do NWP abaixo é outra coisa (vento previsto contra vento medido, antes da curva de potência), mas pode ser redundante com ela: é o risco central, e o braço Vw contra P mede isso.
- **H57** (`strong_baseline.md`): a produção já bate a referência forte nas usinas (+6,66 % e +8,26 % de CRPS completo). Aqui a referência é a própria produção, mais forte que R; nenhum skill contra persistência, climatologia ou NWP cru é reportado sem o skill contra R ao lado (item 4).

Consequências, declaradas antes: (i) a ideia não viu nenhum número do período, mas o período já foi usado por muitos estudos das mesmas usinas, então o portão G75 é **necessário, nunca suficiente**; (ii) o veredito vem **somente** do prospectivo, com o vintage gravado no dia.

### Hipótese

Nas usinas eólicas, acrescentar à receita de produção o vento verificado de D−1, o erro do NWP em D−1 e a razão estimada/verificada de D−1, todos conhecidos na emissão de D, reduz o erro da D+1: RMSE do q50 e CRPS completo menores que os da produção na Cacimbas, sem piora na Malhadinha. O mecanismo esperado: o erro do NWP e o nível do vento medido na véspera carregam o viés local do NWP (altura, rugosidade, esteira) e a persistência do regime de vento, que o NWP sozinho não vê.

### Séries

`cacimbas` (prioridade; o arquivo traz "Bons Ventos Cacimbas 2", "3" e "4") e `malhadinha` (controle), as usinas eólicas de `config/plants.toml`, alvo D+1 00 a 23 h, emissão em D 13:00 BRT. O mapeamento dos nomes do arquivo para cada usina é fixado no commit do código, antes de qualquer número, por nome (lista completa no código e no log), e a soma das gerações das unidades mapeadas é conferida contra a capacidade instalada ANEEL (`config/plants.toml`): uma meia hora com `val_geracaoverificada` acima de 1,05 × capacidade das unidades mapeadas invalida a linha. Unidades do complexo que não aparecem no arquivo (Cacimbas 5 e 7, se for o caso) ficam fora das médias de vento e das somas, e isso é reportado.

### As features (fixadas aqui; mudar qualquer item é outro nome e outro registro)

Corte point-in-time: **a meia hora mais nova usável na emissão de D é a de D−1 23:30** (a hora 23 de D−1 em `data.operational.obs_cutoff`, que já agrega as meias horas 23:00 e 23:30). Nenhuma meia hora de D entra, nem as que o arquivo do dia por acaso trouxer. Tudo em UTC−3 (Fortaleza).

Pré-tratamento, por usina e por meia hora: descartam-se as linhas com `flg_dadoventoinvalido` verdadeiro (qualquer valor diferente de 0, falso ou vazio) e as com `val_ventoverificado` ausente, negativo ou acima de 40 m/s; o vento da usina na meia hora é a média simples das unidades válidas; as gerações são as somas das unidades. Para o vento, cada janela exige pelo menos metade das meias horas válidas (6 de 12 em 6 h, 24 de 48 em 24 h); abaixo disso a feature fica ausente (NaN, que o LightGBM trata nativamente). Nunca se imputa.

Grupo **W** (vento medido):

1. `obs_ws_6h`: média do vento verificado em D−1 18:00..23:30 (12 meias horas);
2. `obs_ws_24h`: média em D−1 00:00..23:30 (48 meias horas).

Grupo **E** (erro do NWP na véspera):

3. `nwp_err_6h` e 4. `nwp_err_24h`: média, nas mesmas janelas, de (vento NWP a 100 m − vento verificado), comparando a hora do NWP com a média das duas meias horas válidas da mesma hora (hora sem meia hora válida fica fora da média). O vento NWP de cada hora de D−1 é a média das colunas de vento a 100 m da usina (GFS, IFS, ICON) **no quadro de produção da emissão de D−2**, isto é, a previsão D+1 que a produção de fato tinha para D−1, com o mesmo prazo da previsão de hoje. Sem o quadro de D−2, o grupo E fica ausente naquele dia.

Grupo **R** (razão estimada/verificada):

5. `est_ver_24h`: Σ `val_geracaoestimada` / Σ `val_geracaoverificada` em D−1 00:00..23:30, sobre as meias horas com as duas gerações presentes; ausente se Σ verificada < 1 % da capacidade × 24 h.

As cinco colunas são as mesmas em todas as 24 horas-alvo de D+1 (informação do dia de emissão). A receita fora delas é a de produção, sem nenhuma outra mudança: o mesmo quadro de features, os mesmos parâmetros do LightGBM quantílico (sem ajuste), o mesmo refit mensal, o mesmo viés recente de 14 dias (H36/H37), a mesma mistura com o conjunto, o mesmo calibrador (`mondrian_median_aci`), o mesmo desconto das paradas programadas e o mesmo recorte em [0, capacidade]. O treino usa a janela de treino da produção; os meses do arquivo que não estiverem em `data/raw/ons_curtailment/` são baixados antes do primeiro ajuste, e as linhas de treino sem a feature ficam NaN (o número delas é reportado).

### H75a: retrospectiva (desenvolvimento, sem veredito)

### Braços

**P** = produção, recalculada pelo mesmo código do estudo, que tem de reproduzir os caches de produção (diferença de q50 > 1e-6 MW em qualquer linha é defeito, para o estudo e não é lida). **V** = P + W + E + R (a variante da sombra). **Vw** = P + W + E (descritivo: o vento sem a razão, que separa o efeito novo do estado do corte de H16, H17 e H33). **Vp** = placebo: V com as cinco colunas permutadas entre dias de emissão dentro de cada mês-calendário, com semente 0 e a **mesma** permutação para as cinco colunas e as 24 horas do dia (mantém a distribuição conjunta e destrói a ligação com o dia). Mesmas linhas nos quatro braços (realizado e q50 finitos em todos).

### Janela e métricas

Dias de emissão **2025-01-01..2026-10-12**, horas sem parada programada, walk-forward com o refit mensal de produção (nenhum ajuste vê o mês que pontua).

- **Primária:** ganho relativo do RMSE do q50 na **Cacimbas**, 1 − RMSE_V / RMSE_P, com IC 95 % de bloco móvel de 7 dias (`models.d1.block_bootstrap_skill`, 1000 sorteios, semente 0).
- **Secundária:** CRPS completo (99 níveis, a definição do protocolo v3) do V contra o P, mesmo ganho e mesmo IC.
- **Controle:** os mesmos ganhos na Malhadinha.
- **Descritivas (não decidem):** os ganhos de Vw e Vp contra P; os ganhos separados em 2025 e em 2026; cobertura do intervalo de 80 %, P(y ≤ q50), por bloco de 6 h-alvo; ganho por estado de corte realizado na hora-alvo (definição da H71); a fração de dias com cada grupo ausente; a importância (ganho) das cinco colunas no último ajuste; o skill de V contra a referência forte R (H57), se R estiver em cache.

### Ressalva de vintage

O histórico do arquivo é o **consolidado**, baixado depois: os valores podem ter sido revisados na pós-operação, e o que a emissão de D teria visto às 12:07 pode ser diferente. Por isso a H75a não tem poder de veredito nem pelo período nem pelo dado. Assim que o gravador write-once `data/ons_detail/` tiver 30 dias, mede-se (descritivo, sem decidir nada) a fração de meias horas e a diferença média absoluta entre o vintage do dia e o consolidado nos três campos usados, por usina; esse número vai para a seção "Resultado" e para a leitura da H75b. A H75b usa **só** o vintage gravado.

### Portão G75 (vira sombra?)

Calculado por `scripts/experiments/plants_obs_wind.py --stage describe`, a criar depois do commit deste registro. Vale se, ao mesmo tempo:

1. **Cacimbas, RMSE do q50:** ganho de V contra P ≥ **2 %** (estimativa pontual) **e** IC 95 % de bloco de 7 dias com limite inferior > 0;
2. **Cacimbas, estabilidade:** estimativa pontual do ganho > 0 em 2025 e em 2026 separadamente (lição da H16: o ganho de 2025 sumiu em 2026);
3. **Cacimbas, placebo:** ganho de V sobre Vp em RMSE do q50 com IC 95 % de bloco de 7 dias com limite inferior > 0 (lição da H16: o placebo já reproduzia parte do ganho);
4. **Cacimbas, CRPS completo:** ganho de V contra P com estimativa pontual > 0;
5. **Malhadinha, controle:** ganho de V contra P em RMSE do q50 e em CRPS completo com estimativa pontual ≥ 0; se algum dos dois tiver IC 95 % com limite superior < 0, o portão **não vale**, mesmo que a Cacimbas passe;
6. **Igualdade:** P reproduz os caches de produção (item de defeito acima).

Se o Vw passar sozinho nos itens 1 a 5 e o V não, o portão não vale para V: a variante com o vento sem a razão é outro nome e outro registro. Se G75 vale, `plants_obs` é declarada em `config/shadow.toml` (H75b abaixo); se não vale, a hipótese fica **descritiva**, nada é emitido, e o rótulo máximo é "candidata a sombra" não exercida. O resultado de G75 é gravado na seção "Resultado", por commit, **antes** de qualquer declaração.

### Vazamento: testes exigidos antes de qualquer número

O código só pode produzir o portão depois de passarem estes testes, todos verificados primeiro em vermelho e depois em verde, no padrão de `test_features_ignore_everything_after_the_publication_cutoff` (`tests/models/test_curtailment_risk.py`) e de `test_predictions_ignore_everything_after_the_cutoff` (`tests/scripts/test_curtailment_tournament.py`):

1. **Point-in-time.** Para cada dia de emissão D, as cinco features usam só meias horas ≤ D−1 23:30 e o NWP do quadro da emissão de D−2; uma meia hora de D presente no arquivo é ignorada.
2. **Envenenamento do futuro, tolerância zero.** Corromper todos os campos do arquivo (vento, flag, gerações) em todas as meias horas posteriores a D−1 23:30 do primeiro dia de um mês do recorte, e todo NWP e todo realizado posteriores ao corte de produção, deve deixar as features e os quantis de V de todos os dias de emissão até D **idênticos** (diferença zero, sem tolerância). Envenenar a partir de D−2 deve mudá-los, para provar que o teste não é vazio.
3. **Controle vermelho permanente.** Uma versão que lê as meias horas de D (ou o vento verificado de D+1) tem de ser apanhada pelo teste 2.
4. **Flag de vento inválido.** Trocar o `val_ventoverificado` das linhas com `flg_dadoventoinvalido` verdadeiro por qualquer valor (inclusive 1e6) não muda nenhuma feature; e uma janela abaixo do mínimo de meias horas válidas dá NaN, nunca um valor.
5. **Produção intacta e replay.** A produção é bit a bit igual com e sem a sombra, e o replay de um log da sombra é exato.
6. **Vintage (só H75b).** Na emissão prospectiva, as features vêm só do arquivo gravado em `data/ons_detail/` para o dia D; trocar o consolidado em `data/raw/` não muda a emissão da sombra.

### H75b: prospectiva (a única com poder de veredito)

Só existe se G75 valer. Nome `plants_obs` (`config/shadow.toml`, `scope = "plants"`, `techs = ["eol"]`, `primary = "crps"`), receita = V, ajustada e refeita com o mesmo refit mensal.

- **Dado:** na emissão de D, **só** o vintage arquivado no dia pelo gravador write-once `data/ons_detail/`, com `issued_at`/hora de gravação anterior à emissão. Sem o arquivo de D gravado a tempo, não há emissão da sombra naquele dia; nunca se preenche depois, nunca se usa o consolidado, nunca se cai para D−2. O treino usa o histórico consolidado (o mesmo da H75a), o que é declarado: a diferença de vintage entre treino e emissão faz parte do que o prospectivo mede.
- **Start:** o dia seguinte ao 30º dia gravado pelo gravador (não antes de G75 estar gravado por commit), escrito em `config/shadow.toml` no commit da declaração. Os 30 dias servem à medida de vintage acima e a provar que o gravador é estável; nenhum número de acurácia é lido neles.
- **Log:** write-once em `data/forecasts/shadow/plants_obs/`, com `issued_at`, as cinco features usadas e o nome do arquivo de vintage. Falha da sombra nunca afeta a produção.

### Família de Holm (política do ledger, item 6)

A incumbente equivalente é a **produção** das usinas (o mesmo q50 e a mesma faixa; `plants_cqr` e `plants_cutband` mudam só o calibrador). `plants_obs` só entra na família de promoção se V vencer P no recorte 2026-01-01..2026-10-12 da H75a, com IC 95 % de bloco de 7 dias > 0 em CRPS completo **e** em RMSE do q50, por usina; o recorte já foi visto pelo portão, e isso é declarado. Com as duas usinas, a família passa de **m = 11 para m = 13**; só a Cacimbas, m = 12; nenhuma, a sombra fica **descritiva** (`family = false`) e m continua 11.

### Comparação PRIMÁRIA

Placar `scripts/shadow.py scoreboard`, dias de emissão a partir do `start`, gravados antes da primeira hora-alvo, com as 24 horas-alvo publicadas e emissão nos dois braços. **H75-C** (Cacimbas) e **H75-M** (Malhadinha): V contra a produção, CRPS completo diário. Teste: Diebold-Mariano com variância HAC (lag de 6 dias) e correção HLN (h = 1), `evaluation.significance.dm_test_by_day`, **Holm** sobre a família de promoção inteira na data da leitura.

**Critério de aceitação**, por usina, mecânico, n ≥ 90 dias de emissão, todos ao mesmo tempo:

1. diferença média de CRPS completo de V contra a produção < 0 e p de Holm < 0,05;
2. ganho de RMSE do q50 com IC 95 % de bloco de 7 dias que exclui 0;
3. cobertura do intervalo de 80 % em 0,80 ± 0,03 e P(y ≤ q50) em 0,50 ± 0,05;
4. na Malhadinha, nenhuma piora: diferença média de CRPS completo contra a produção ≤ 0.

Rótulos: 1 a 4 → **candidata a promoção** (nada vira produção por este estudo; mudar a receita servida é decisão do Tier 1 e exige o gate de produção). CRPS significativamente pior (diferença > 0, p de Holm < 0,05) → **rejeitada**. Parada pelas regras de abandono → **abandonada**. O resto → **inconclusiva**. Sem célula, os itens são lidos como descrição. Com n < 90, nada promove.

**Data da leitura:** o 90º dia de emissão válida mais 2 dias (atraso do ONS), uma vez, por usina; desliza um dia a cada dia sem emissão válida. Ler antes não dá veredito.

### Critérios de abandono (leitura semanal, só para parar a emissão; não são veredito)

A sombra passa a `status = "retired"` (os logs ficam) se, em qualquer leitura:

1. **dados:** mais de 15 % dos dias dos últimos 30 sem emissão válida (sem vintage gravado a tempo, ou com o grupo W ausente), com pelo menos 30 dias de janela;
2. **vintage:** a medida de vintage mostra mais de 10 % das meias horas de vento revisadas, ou o ONS muda o formato, o nome ou a semântica dos campos usados;
3. **acurácia:** com pelo menos 60 dias, skill de CRPS completo de V sobre a produção ≤ −3 % com limite superior do IC 95 % de bloco de 7 dias < 0, em qualquer usina;
4. **Malhadinha:** com pelo menos 60 dias, skill de CRPS completo < 0 com limite superior do IC < 0 na Malhadinha; a célula dela para, mesmo que a Cacimbas continue;
5. **cobertura:** com pelo menos 60 dias, cobertura do intervalo de 80 % fora de 0,80 ± 0,06 em qualquer usina;
6. **suplantada ou quebrada:** a receita de produção das usinas muda, a receita de V muda, ou o artefato fica sem refit além do limite de idade (`check_model_age` recusa) e o refit não é recuperado em 5 dias.

Parar não muda o que já foi emitido: a leitura final usa os dias emitidos, e com n < 90 nada promove.

### O que NÃO conta como evidência

- Qualquer métrica de 2025-01-01..2026-10-12, inclusive o portão G75 e a checagem do item 6.
- Qualquer número calculado com o vintage consolidado no lugar do gravado no dia, e qualquer dia anterior ao `start`, por replay ou backfill.
- Leituras com n < 90, leituras semanais e qualquer p-valor delas.
- Os braços Vw e Vp, os recortes por bloco, por ano, por estado de corte e a importância das features: descrevem, não decidem.
- Qualquer variante derivada depois de ver resultado (outras janelas, outro limiar de meias horas válidas, só W, só E, só R, outro NWP de referência, o vento por unidade no lugar da média, defasagem 2): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda a emissão de produção, a receita, o calibrador nem a faixa servida das usinas. Não aparece no site, no digest semanal (`scripts/weekly_digest.py`, salvo a aplicação mecânica destas regras de abandono), nos endpoints nem em produto nenhum antes do veredito. Não usa o vento verificado como alvo nem como avaliação. Não reajusta nada depois de ver resultado. Não muda `config/eval_protocol.toml`.

### Fora do escopo

O NE agregado e a solar; a reemissão da noite (H68) e a atualização da manhã; usar o vento medido como alvo intermediário (curva de potência) ou para corrigir o NWP antes do modelo; o P(corte) da H18; outros conjuntos do ONS.

### Como rodar (a criar depois do commit deste registro)

```
PYTHONPATH=src:scripts python scripts/experiments/plants_obs_wind.py --stage describe
PYTHONPATH=src:scripts python scripts/shadow.py scoreboard
```

## Resultado

Gerado por `scripts/experiments/plants_obs_wind.py --stage describe` em 2026-10-21. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a variante vira sombra (portão G75), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto.

Insumos: o histórico **consolidado** de `restricao_coff_eolica_detail` (arquivos mensais `.parquet` do bucket do ONS, 2024-02..2026-10, em `data/raw/ons_detail/`, baixados em 2026-10-21 por `--stage fetch`; ressalva de vintage do pré-registro), o quadro de produção das usinas (`plants_d1.plant_frame` com GFS + IFS + ICON, `complete_rows`), com a série das usinas no vintage do commit `04d5e55` (o mesmo com que os caches de produção de 2026-10-14 foram calculados, conferido linha a linha; o arquivo vivo tem revisões do ONS de outubro de 2026 que mudariam o viés de 14 dias e quebrariam o item 6), a receita eólica (`WIND_PARAMS`, parada antecipada temporal, refit mensal desde 2024-10, viés de 14 dias), a mistura de produção (0,2 LightGBM + 0,8 dos membros AnEn, N-HiTS e TFT, do cache walk-forward de produção, que não leem as cinco colunas) e o calibrador `mondrian_median_aci`. Os testes de vazamento e de igualdade do pré-registro (`tests/experiments/test_plants_obs_wind.py`: point-in-time, envenenamento com tolerância zero, controle vermelho permanente, flag inválida, P bit a bit) passaram, vermelhos antes do código e verdes depois, antes deste número. Paradas programadas: `config/outages.toml` não tem nenhuma nas duas usinas.

Mapeamento (fixado no código antes de qualquer número, por `nom_usina`, `id_ons` conferido): Cacimbas = Bons Ventos Cacimbas 2 (CEEBC2, 23.1 MW), Bons Ventos Cacimbas 3 (CEEBC3, 14.7 MW), Bons Ventos Cacimbas 4 (CEEBC4, 10.5 MW), Bons Ventos Cacimbas 5 (CEEBC5, 21 MW), Bons Ventos Cacimbas 7 (CEEBC7, 16.8 MW), soma 86.1 MW = capacidade ANEEL; as cinco unidades estão no arquivo, nenhuma fica fora. Malhadinha = Malhadinha 1 (CEEMAU, 23,1 MW). "Cacimbas 1" (Conj. Trairí) é outra usina e não entra.

Igualdade (item 6): o braço P recalculado contra os caches de produção, maior |Δq50| em MW (linhas; faltantes):

- Cacimbas: LightGBM (`operational_d1_preds_plant_cacimbas_b_adv`) 0.00e+00 (17646; 0), semente final (`calib_seed_cacimbas`, viés + mistura) 0.00e+00 (17646; 0) → reproduz.
- Malhadinha: LightGBM (`operational_d1_preds_plant_malhadinha_b_adv`) 0.00e+00 (17646; 0), semente final (`calib_seed_malhadinha`, viés + mistura) 0.00e+00 (17646; 0) → reproduz.

### Portão G75

Ganho = 1 − RMSE_arm / RMSE_ref do q50 (ou 1 − CRPS/CRPS_ref, CRPS completo de 99 níveis em fração da capacidade), IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0). Mesmas horas nos quatro braços (realizado, q50 e grade densa finitos em todos); dias de emissão da janela no quadro de produção (650 no calendário; os outros caem nas lacunas de NWP de `complete_rows`): Cacimbas 647 (usados 647), Malhadinha 647 (usados 647).

| usina | dias | horas | RMSE P / V / Vw / Vp (MW) | ganho RMSE V vs P | V vs Vp | CRPS/cap P / V | ganho CRPS V vs P | V 2025 | V 2026 |
|---|---|---|---|---|---|---|---|---|---|
| Cacimbas | 647 | 15438 | 17.603 / 17.611 / 17.609 / 17.604 | -0.05 % [-0.14; +0.05] | -0.04 % [-0.16; +0.08] | 0.1126 / 0.1127 | -0.08 % [-0.18; +0.04] | -0.02 % [-0.16; +0.10] | -0.09 % [-0.20; +0.02] |
| Malhadinha | 647 | 15438 | 4.858 / 4.857 / 4.855 / 4.856 | +0.02 % [-0.10; +0.18] | -0.02 % [-0.17; +0.13] | 0.1153 / 0.1153 | +0.01 % [-0.13; +0.16] | +0.08 % [-0.08; +0.29] | -0.08 % [-0.25; +0.07] |

Itens: 1 (Cacimbas, ganho RMSE ≥ 2 % e IC > 0) não; 2 (pontual > 0 em 2025 e em 2026) não; 3 (V sobre Vp com IC > 0) não; 4 (CRPS pontual > 0) não; 5 (Malhadinha, RMSE e CRPS pontuais ≥ 0 e nenhum IC com limite superior < 0) sim; 6 (igualdade) sim.

**Resultado de G75:** **não vale**: a hipótese fica **descritiva**, nada é emitido, nenhuma sombra é declarada, e o rótulo máximo é "candidata a sombra" não exercida.

<!-- G75 {"holds": false, "items": {"1_rmse": false, "2_years": false, "3_placebo": false, "4_crps": false, "5_malhadinha": true, "6_equality": true}, "vw_alone": false} -->

### Descritivas (não decidem)

Ganhos de Vw e do placebo Vp contra P, e por ano:

| usina | RMSE Vw vs P | RMSE Vp vs P | Vw vs Vp | CRPS Vw vs P | CRPS Vp vs P | Vw 2025 / 2026 (RMSE) | Vp 2025 / 2026 (RMSE) | CRPS V 2025 / 2026 |
|---|---|---|---|---|---|---|---|---|
| Cacimbas | -0.03 % [-0.11; +0.04] | -0.01 % [-0.08; +0.07] | -0.03 % [-0.13; +0.08] | -0.05 % [-0.15; +0.04] | -0.00 % [-0.09; +0.08] | -0.01 % [-0.12; +0.11] / -0.08 % [-0.17; -0.01] | +0.06 % [-0.03; +0.16] / -0.12 % [-0.27; +0.00] | -0.06 % [-0.21; +0.08] / -0.10 % [-0.25; +0.06] |
| Malhadinha | +0.07 % [-0.08; +0.28] | +0.04 % [-0.08; +0.18] | +0.03 % [-0.12; +0.22] | +0.01 % [-0.13; +0.22] | +0.04 % [-0.08; +0.17] | +0.17 % [-0.05; +0.47] / -0.12 % [-0.24; -0.01] | +0.02 % [-0.15; +0.21] / +0.08 % [-0.03; +0.21] | +0.08 % [-0.10; +0.29] / -0.09 % [-0.30; +0.10] |

Cobertura do intervalo de 80 % e P(y ≤ q50), total e por bloco de 6 h-alvo (00–05, 06–11, 12–17, 18–23):

| usina | braço | cobertura (total; blocos) | P(y ≤ q50) (total; blocos) |
|---|---|---|---|
| Cacimbas | P | 0.799; 0.790 / 0.794 / 0.807 / 0.806 | 0.523; 0.477 / 0.529 / 0.555 / 0.533 |
| Cacimbas | V | 0.799; 0.790 / 0.794 / 0.806 / 0.805 | 0.523; 0.477 / 0.530 / 0.555 / 0.531 |
| Cacimbas | Vw | 0.799; 0.790 / 0.794 / 0.807 / 0.805 | 0.523; 0.476 / 0.528 / 0.555 / 0.532 |
| Cacimbas | Vp | 0.799; 0.790 / 0.794 / 0.808 / 0.805 | 0.522; 0.477 / 0.526 / 0.555 / 0.532 |
| Malhadinha | P | 0.807; 0.810 / 0.796 / 0.813 / 0.809 | 0.534; 0.461 / 0.590 / 0.579 / 0.505 |
| Malhadinha | V | 0.807; 0.808 / 0.800 / 0.811 / 0.808 | 0.534; 0.459 / 0.590 / 0.581 / 0.506 |
| Malhadinha | Vw | 0.807; 0.811 / 0.798 / 0.811 / 0.809 | 0.533; 0.461 / 0.589 / 0.579 / 0.503 |
| Malhadinha | Vp | 0.807; 0.811 / 0.797 / 0.813 / 0.809 | 0.533; 0.461 / 0.590 / 0.578 / 0.504 |

Ganho de V contra P por estado de corte **realizado** na hora-alvo (H71: corte do ONS > 1 % da capacidade):

- Cacimbas: sem corte (10124 h) RMSE -0.10 % [-0.19; +0.00], CRPS -0.11 % [-0.23; +0.00]; com corte (5290 h) RMSE +0.04 % [-0.14; +0.20], CRPS -0.01 % [-0.19; +0.19]
- Malhadinha: sem corte (10444 h) RMSE -0.03 % [-0.17; +0.10], CRPS -0.03 % [-0.18; +0.12]; com corte (4970 h) RMSE +0.15 % [-0.07; +0.40], CRPS +0.10 % [-0.19; +0.38]

Dias da janela com cada grupo ausente, linhas de treino com a feature NaN e importância (ganho) no último ajuste do V (q50):

- Cacimbas: ausentes W 0.0 %, E 1.1 %, R 0.2 %; linhas de treino (de 22655) com NaN: `obs_ws_6h` 24, `obs_ws_24h` 0, `nwp_err_6h` 173, `nwp_err_24h` 86, `est_ver_24h` 24; importância: `obs_ws_6h` 0.0 % (#28 de 35), `obs_ws_24h` 0.1 % (#22 de 35), `nwp_err_6h` 0.1 % (#24 de 35), `nwp_err_24h` 0.1 % (#26 de 35), `est_ver_24h` 1.3 % (#13 de 35).
- Malhadinha: ausentes W 0.0 %, E 1.1 %, R 0.3 %; linhas de treino (de 22655) com NaN: `obs_ws_6h` 4097, `obs_ws_24h` 4121, `nwp_err_6h` 4205, `nwp_err_24h` 4166, `est_ver_24h` 72; importância: `obs_ws_6h` 0.8 % (#17 de 35), `obs_ws_24h` 0.9 % (#15 de 35), `nwp_err_6h` 0.3 % (#24 de 35), `nwp_err_24h` 0.6 % (#20 de 35), `est_ver_24h` 0.8 % (#16 de 35).

Contra a referência forte R da H57 (QR linear, cache `data/processed/strong_baseline/`, mesmo calibrador):

- Cacimbas: P vs R RMSE +9.65 % [+7.37; +12.09], CRPS +6.66 % [+4.71; +8.48]; V vs R RMSE +9.61 % [+7.34; +12.06], CRPS +6.58 % [+4.64; +8.39].
- Malhadinha: P vs R RMSE +12.66 % [+9.52; +15.30], CRPS +8.27 % [+5.96; +10.50]; V vs R RMSE +12.68 % [+9.54; +15.37], CRPS +8.28 % [+5.93; +10.58].

Ressalva de vintage: o gravador write-once `data/ons_detail/` tem 1 dia gravado (2026-10-20); a medida de vintage do pré-registro (fração de meias horas revisadas e diferença média absoluta, por usina) fica para quando houver 30 dias.
