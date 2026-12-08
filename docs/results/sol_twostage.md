# Solar do NE em duas etapas: potencial × retenção (H78)

## Pré-registro

Escrito em 2026-10-21 **antes** de qualquer código e de qualquer número desta hipótese. Nenhum modelo do potencial, modelo de retenção, acurácia, CRPS, cobertura ou correlação entre retenção e as features abaixo foi calculado antes do congelamento do texto desta seção. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo (`scripts/shadow.py scoreboard`), com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** (item 7), antes do código.

O estudo tem duas partes, registradas juntas aqui: **H78a**, retrospectiva e de desenvolvimento, que só decide se a variante vira sombra; e **H78b**, prospectiva, a única com poder de veredito.

### Origem da hipótese, e o que ela já viu

A ideia é o item 4 da pesquisa de 2026-10-21 ("potencial × corte em duas etapas, solar do NE primeiro"). Ela já viu, e declara, estes números do mesmo período:

- **H65** (`ons_potential_ne.md`): na solar do NE, médias horárias de realizado `y` 2 119 MW, corte 730 MW e potencial `T = y + corte` 2 849 MW (o corte é cerca de 26 % do potencial); a nossa q50 de produção já embute parte do corte; somar o corte de D−1 à q50 (`ours_pot_lag2`) piora muito (RMSE 990 contra 670 MW). Escopo do arquivo de corte: 0,969 da soma do `ons_hourly`.
- **`curtailment_d1.py`** (sem doc; relatório em `data/processed/curtailment_d1_report.md`, citado na nota do ledger): na solar do NE, 4 colunas de estado do corte somadas ao modelo (b) não ganham (Δskill −0,001 com lag 1, +0,007 [−0,000; +0,013] com lag 2, placebos entre −0,002 e +0,001); a retenção diária tem correlação 0,28 com a de dois dias antes e 0,45 com a média de 7 dias; o modelo (b) treinado no potencial tem skill 0,179 contra a persistência do potencial e cobertura 0,793 no potencial; no dia 2026-10-12 o corte explica 99 % da falta abaixo da faixa; em todo o teste, 85 % da energia abaixo do q10 calibrado é corte.
- **H16, H17 e H20** (`potential_target.md`, `curtailment_tournament.md`): nas **usinas eólicas**, prever o possível e a retenção separados e combinar por Monte Carlo (variantes b, c e E) **perdeu** do modelo atual (−1,8 % a −14,8 % de RMSE); o modelo do possível era melhor no possível, mas a retenção sobrando por prever estragava o realizado.
- **H73** (`cacimbas_cut_drivers.md`): o nível de sol e de vento do NE vai junto com o corte das usinas, hora a hora.
- **H55** (`ne_solar_points.md`, sombra `sol_points`): índices regionais de GHI e nuvem na solar do NE, em sombra desde 2026-10-19; muda as features, não o alvo.

O que esta hipótese tem de diferente das que perderam: (i) a série é a **solar agregada do NE**, onde o corte é estrutural e grande (cerca de 26 % do potencial, contra uma fração menor nas usinas eólicas); (ii) a retenção não é sorteada independente por Monte Carlo, é um **valor esperado por hora** de um modelo cujas entradas incluem o **vento previsto do NE** e o **sol previsto do NE** para o dia-alvo (o excesso de oferta, que H73 associa ao corte), e não só a persistência do corte, que `curtailment_d1.py` já mostrou fraca. Consequências, declaradas antes: (a) o período já foi usado por muitos estudos da solar do NE, então o portão G78 é **necessário, nunca suficiente**; (b) o veredito vem **somente** do prospectivo.

### Hipótese

Na solar do NE, prever o potencial `T` (realizado + corte do ONS) com a receita de produção e multiplicá-lo por uma retenção esperada `r̂` por hora, prevista com o sol e o vento previstos do NE para D+1, o calendário e o estado recente do corte, reduz o erro da D+1 contra o **realizado**: CRPS completo e RMSE do q50 menores que os da produção. O mecanismo esperado: o alvo potencial é físico (sol e nuvem), mais limpo que o realizado; o corte, que hoje o modelo aprende misturado ao tempo, passa a ter entradas próprias.

### Série

`ne_sol` (solar agregada do NE, `ons_hourly`), alvo D+1 00 a 23 h, emissão em D 13:00 BRT, horas de dia pela máscara do protocolo (`clearsky_ghi > 0`). A eólica do NE fica **fora** (ver "Fora do escopo"). Tudo em UTC−3 (Fortaleza).

### Dados

- **Realizado `y`:** o alvo de produção (`ons_hourly`, `ne_sol`), o mesmo de `scripts/operational_d1.py`.
- **Corte:** `cut_mw` horário da solar do NE de `data.sources.ons_curtailment.load_hourly` (arquivo `restricao_coff_fotovoltaica`, de 2024-04). **Potencial** `T = y + cut_mw`, recortado em [0, `scale`·1,5] (o recorte só elimina erro de arquivo; o número de horas recortadas é reportado). Hora com `y` presente e corte ausente: `T` ausente (a linha não entra no treino do potencial nem da retenção; continua sendo pontuada contra `y`).
- **Corte point-in-time:** a hora mais nova usável na emissão de D é **D−1 23:00** (`data.operational.obs_cutoff`, `PUBLICATION_LAG_DAYS = 1`, a mesma premissa do realizado na produção). Nenhuma hora de D entra.

### Os dois modelos (fixados aqui; mudar qualquer item é outro nome e outro registro)

**Etapa 1, potencial.** A receita de produção da solar (`operational_d1.py`, modelo b multi-NWP): as mesmas colunas, os mesmos parâmetros do LightGBM quantílico (`models.d1._PARAMS`, sem ajuste), a mesma grade de quantis, o mesmo refit mensal walk-forward, a mesma normalização pelo `scale` de produção, com duas trocas e só elas: (1) o alvo é `T` no lugar de `y`; (2) as colunas autorregressivas (`last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1`) são calculadas sobre `T` com o mesmo corte point-in-time. O treino começa em **2024-04-01** (primeiro mês do arquivo de corte da solar), no lugar de 2024-03-01; linhas com colunas autorregressivas sem histórico ficam NaN (tratado nativamente pelo LightGBM).

**Etapa 2, retenção.** Alvo `r = y / T` nas horas de treino com `clearsky_ghi > 0` e `T ≥ 2 %` do `scale`, recortado em [0, 1]. Modelo: LightGBM de regressão (`objective = "regression"`, L2), com os parâmetros de `models.d1._PARAMS` exceto os do quantil, sem ajuste, **peso = `T`** (a retenção de horas de muito sol pesa mais, como a energia), refit mensal walk-forward junto com a etapa 1, treino desde 2024-04-01. Colunas, todas conhecidas na emissão:

1. calendário: `hour`, `doy_sin`, `doy_cos`, `dow`, `hol_today` e as colunas de `data.cut_features.CAL_COLS` (`is_sat`, `is_sun`, `hol_eve`, `hol_after`, `hol_bridge`, `hol_uf`);
2. sol previsto do NE: as colunas de NWP do quadro de produção da solar na mesma linha (as mesmas que a etapa 1 lê);
3. vento previsto do NE: as colunas de NWP do quadro de produção da **eólica** do NE (GFS, IFS e ICON a 100 m nos sítios de produção) na mesma hora-alvo e na mesma emissão, mais a média delas no dia-alvo inteiro (00 a 23 h);
4. estado do corte da solar do NE, lido até D−1 23:00: `ret_d1_hour` (retenção na mesma hora do relógio em D−1), `ret_d1_day` (Σy / ΣT de D−1 nas horas de dia), `ret_7d` (Σy / ΣT de D−7..D−1 nas horas de dia) e `ret_7d_hour` (Σy / ΣT da mesma hora do relógio em D−7..D−1); denominador abaixo de 2 % do `scale` × horas → NaN.

**Combinação.** Para cada quantil `τ` da grade de produção, `q_τ(V) = q_τ(T̂) × r̂`, com `r̂` recortado em [0, 1] e `r̂ = 1` onde `clearsky_ghi = 0`. Como `r̂ ≥ 0`, a ordem dos quantis se mantém. A incerteza da retenção **não** entra nos quantis brutos (simplificação declarada; o calibrador a absorve na faixa). Depois disso, exatamente o pós-processamento de produção da solar: o calibrador `mondrian_median_aci_sunrise` sobre os resíduos da própria variante (aquecimento de 2024-10-01 a 2024-12-31, não pontuado, como a produção), o desconto das paradas programadas e o recorte em [0, capacidade].

### H78a: retrospectiva (desenvolvimento, sem veredito)

#### Braços

- **P** = produção, recalculada pelo mesmo código do estudo, que tem de reproduzir o cache `operational_d1_preds_sol_b_mnwp.parquet` (diferença de q50 > 1e-6 MW em qualquer linha é defeito do estudo, que não é lido).
- **V** = as duas etapas acima (a variante da sombra).
- **Vc** (descritivo): a etapa 1 de V vezes uma retenção sem modelo, `r̂ = ret_7d_hour` (NaN → `ret_7d`; NaN → 1). Mede se o ganho, havendo, vem do modelo de retenção ou só da troca de alvo.
- **Vo** (descritivo, oráculo, não implantável): a etapa 1 de V vezes a retenção **realizada** da hora-alvo. Cota do que a etapa 1 sozinha permite.
- **Vp** (placebo): V com as colunas dos grupos 3 e 4 da retenção (vento previsto e estado do corte) permutadas entre dias de emissão dentro de cada mês-calendário, semente 0, a **mesma** permutação para todas essas colunas e para as 24 horas do dia, no treino e na previsão. Calendário, hora e sol previsto ficam reais.

Mesmas linhas em todos os braços (realizado e q50 finitos em todos).

#### Janela e métricas

Dias de emissão **2025-01-01..2026-10-12**, horas de dia, walk-forward com o refit mensal (nenhum ajuste vê o mês que pontua).

- **Primária:** ganho relativo do **CRPS completo** (99 níveis, distribuição alinhada, a definição do protocolo v3) de V contra P, `1 − CRPS_V / CRPS_P`, com IC 95 % de bloco móvel de 7 dias (`models.d1.block_bootstrap_skill`, 1000 sorteios, semente 0).
- **Secundária:** ganho relativo do RMSE do q50 de V contra P, mesmo IC.
- **Descritivas (não decidem):** os mesmos ganhos de Vc, Vo e Vp contra P; os ganhos separados em 2025 e em 2026; cobertura do intervalo de 80 % e P(y ≤ q50), por bloco de 6 h-alvo; ganho por estado de corte realizado na hora-alvo (`cut_frac` ≤ 1 % contra > 1 %); o erro da etapa 1 contra `T` (RMSE e CRPS do potencial) e o erro de `r̂` contra a retenção realizada (RMSE ponderado por `T`); a importância (ganho) das colunas da retenção no último ajuste; o número de horas sem `T`; o skill de V contra a referência forte R (H57), se R estiver em cache (item 4).

#### Portão G78 (vira sombra?)

Calculado por `scripts/experiments/sol_twostage.py --stage describe`, a criar depois do commit deste registro. Vale se, ao mesmo tempo:

1. **CRPS completo:** ganho de V contra P ≥ **2 %** (estimativa pontual) **e** IC 95 % de bloco de 7 dias com limite inferior > 0;
2. **RMSE do q50:** ganho de V contra P com IC 95 % de bloco de 7 dias com limite inferior > 0;
3. **Estabilidade:** estimativa pontual do ganho de CRPS completo > 0 em 2025 e em 2026 separadamente (lição da H16);
4. **Placebo:** ganho de CRPS completo de V sobre Vp com IC 95 % de bloco de 7 dias com limite inferior > 0;
5. **Cobertura:** cobertura do intervalo de 80 % de V em 0,80 ± 0,03 nas horas de dia;
6. **Igualdade:** P reproduz o cache de produção (item de defeito acima).

Se Vc passar nos itens 1 a 5 e V não, o portão **não vale** para V: a retenção sem modelo é outro nome e outro registro. Se G78 vale, `sol_twostage` é declarada em `config/shadow.toml` (H78b); se não vale, a hipótese fica **descritiva**, nada é emitido, e o rótulo máximo é "candidata a sombra" não exercida. O resultado de G78 é gravado na seção "Resultado", por commit, **antes** de qualquer declaração.

#### Ressalva de vintage

O histórico do arquivo de corte é o **consolidado** (o ONS regravou 2024-04..2026-05 em 2026-10-05): o que a emissão de D teria visto pode diferir. Isso afeta o alvo `T` do treino e as colunas do grupo 4. Por isso a H78a não tem poder de veredito nem pelo período nem pelo dado.

### Vazamento: testes exigidos antes de qualquer número

O código só pode produzir o portão depois de passarem estes testes, todos verificados primeiro em vermelho e depois em verde, no padrão de `test_predictions_ignore_everything_after_the_cutoff` (`tests/scripts/test_curtailment_tournament.py`):

1. **Point-in-time.** Para cada dia de emissão D, as colunas autorregressivas sobre `T` e as do grupo 4 usam só horas ≤ D−1 23:00; uma hora de D presente no arquivo de corte é ignorada.
2. **Envenenamento do futuro, tolerância zero.** Corromper o realizado, o corte e todo NWP posteriores ao corte de produção do primeiro dia de um mês do recorte deve deixar as colunas e os quantis de V de todos os dias de emissão até D **idênticos** (diferença zero). Envenenar a partir de D−2 deve mudá-los, para provar que o teste não é vazio.
3. **Controle vermelho permanente.** Uma versão que lê o corte de D (ou a retenção de D+1) tem de ser apanhada pelo teste 2.
4. **Os modelos não veem o mês pontuado.** Os ajustes das duas etapas usados no mês M só têm alvos realizados antes do primeiro dia de M.
5. **Produção intacta e replay.** A produção é bit a bit igual com e sem a sombra, e o replay de um log da sombra é exato.

### H78b: prospectiva (a única com poder de veredito)

Só existe se G78 valer. Nome `sol_twostage` (`config/shadow.toml`, `scope = "ne"`, `techs = ["sol"]`, `primary = "crps"`), receita = V, com o mesmo refit mensal.

- **Dado:** na emissão de D, o arquivo de corte do mês como estiver publicado no S3 do ONS no momento da emissão (o que a produção já assume às 13:00), com `Last-Modified`, ETag e sha256 gravados no log. Sem as horas de D−1 no arquivo na hora da emissão, não há emissão da sombra naquele dia; nunca se preenche depois e nunca se cai para D−2. O treino usa o histórico consolidado (o mesmo da H78a), o que é declarado: a diferença de vintage entre treino e emissão faz parte do que o prospectivo mede.
- **Start:** o dia seguinte ao commit que declara a sombra (não antes de G78 estar gravado por commit), escrito em `config/shadow.toml` nesse commit.
- **Log:** write-once em `data/forecasts/shadow/sol_twostage/`, com `issued_at`, `r̂` por hora e a identificação do arquivo de corte. Falha da sombra nunca afeta a produção.

### Família de Holm (política do ledger, item 6)

A incumbente equivalente é a **produção** da solar do NE (`sol_points` muda as features, não o alvo, e não é incumbente). `sol_twostage` só entra na família de promoção se V vencer P no recorte 2026-01-01..2026-10-12 da H78a, com IC 95 % de bloco de 7 dias > 0 em CRPS completo **e** em RMSE do q50; o recorte já foi visto pelo portão, e isso é declarado. Entrando, a família passa de **m = 11 para m = 12**; sem isso, a sombra fica **descritiva** (`family = false`) e m continua 11.

### Comparação PRIMÁRIA

Placar `scripts/shadow.py scoreboard`, dias de emissão a partir do `start`, gravados antes da primeira hora-alvo, com as 24 horas-alvo publicadas e emissão nos dois braços. **H78-S** (solar do NE): V contra a produção, CRPS completo diário. Teste: Diebold-Mariano com variância HAC (lag de 6 dias) e correção HLN (h = 1), `evaluation.significance.dm_test_by_day`, **Holm** sobre a família de promoção inteira na data da leitura.

**Critério de aceitação**, mecânico, n ≥ 90 dias de emissão, todos ao mesmo tempo:

1. diferença média de CRPS completo de V contra a produção < 0 e p de Holm < 0,05;
2. ganho de RMSE do q50 com IC 95 % de bloco de 7 dias que exclui 0;
3. cobertura do intervalo de 80 % em 0,80 ± 0,03 e P(y ≤ q50) em 0,50 ± 0,05, nas horas de dia.

Rótulos: 1 a 3 → **candidata a promoção** (nada vira produção por este estudo; mudar a receita servida é decisão do Tier 1 e exige o gate de produção). CRPS significativamente pior (diferença > 0, p de Holm < 0,05) → **rejeitada**. Parada pelas regras de abandono → **abandonada**. O resto → **inconclusiva**. Sem célula, os itens são lidos como descrição. Com n < 90, nada promove.

**Data da leitura:** o 90º dia de emissão válida mais 2 dias (atraso do ONS), uma vez; desliza um dia a cada dia sem emissão válida. Ler antes não dá veredito.

### Critérios de abandono (leitura semanal, só para parar a emissão; não são veredito)

A sombra passa a `status = "retired"` (os logs ficam) se, em qualquer leitura:

1. **dados:** mais de 15 % dos dias dos últimos 30 sem emissão válida (arquivo de corte sem D−1 na emissão), com pelo menos 30 dias de janela;
2. **fonte:** o ONS muda o formato, o nome ou a semântica do arquivo de corte da solar;
3. **acurácia:** com pelo menos 60 dias, skill de CRPS completo de V sobre a produção ≤ −3 % com limite superior do IC 95 % de bloco de 7 dias < 0;
4. **cobertura:** com pelo menos 60 dias, cobertura do intervalo de 80 % fora de 0,80 ± 0,06;
5. **suplantada ou quebrada:** a receita de produção da solar muda, a receita de V muda, ou o artefato fica sem refit além do limite de idade (`check_model_age` recusa) e o refit não é recuperado em 5 dias.

Parar não muda o que já foi emitido: a leitura final usa os dias emitidos, e com n < 90 nada promove.

### O que NÃO conta como evidência

- Qualquer métrica de 2025-01-01..2026-10-12, inclusive o portão G78 e a checagem do item 6.
- Qualquer dia anterior ao `start`, por replay ou backfill.
- Leituras com n < 90, leituras semanais e qualquer p-valor delas.
- Os braços Vc, Vo e Vp, os recortes por ano, por bloco e por estado de corte, os erros de cada etapa e a importância das colunas: descrevem, não decidem.
- Qualquer variante derivada depois de ver resultado (outra combinação, quantis da retenção, Monte Carlo, outro limiar de `T`, outro peso, retenção por bloco, sem o vento, sem o estado do corte, defasagem 2, outro início de treino, o mesmo desenho na eólica): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda a emissão de produção, a receita, o calibrador nem a faixa servida da solar do NE. Não aparece no site, no digest semanal (`scripts/weekly_digest.py`, salvo a aplicação mecânica destas regras de abandono), nos endpoints nem em produto nenhum antes do veredito. Não publica o potencial nem a retenção como produto. Não reajusta nada depois de ver resultado. Não muda `config/eval_protocol.toml`.

### Fora do escopo

A eólica do NE (o mesmo desenho lá é outro registro, só depois do resultado da solar) e as usinas (já testadas em H16, H17 e H20); os campos por usina do arquivo `restricao_coff_fotovoltaica_detail` (`flg_geracaorestrita`, `val_geracaoestimada`), que o gravador `data/ons_detail/` só tem desde 2026-10-20; a reemissão da noite (H68); o P(corte) da H18.

### Como rodar (a criar depois do commit deste registro)

```
PYTHONPATH=src:scripts python scripts/experiments/sol_twostage.py --stage describe
PYTHONPATH=src:scripts python scripts/shadow.py scoreboard
```

## Resultado

Gerado por `scripts/experiments/sol_twostage.py --stage describe` em 2026-10-21. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a variante vira sombra (portão G78), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto.

Insumos: o quadro de produção da solar do NE (`operational_d1._multi_frames`, GFS + IFS + ICON, lacunas de NWP descartadas), o realizado de `data/raw/ons/ne_sol` (até 2026-10-12 23:00:00-03:00), o corte horário de `restricao_coff_fotovoltaica` (histórico **consolidado** em `data/raw/ons_curtailment/`, 2024-04-01 00:00:00-03:00..2026-10-12 23:00:00-03:00; ressalva de vintage do pré-registro), as colunas de vento a 100 m do quadro de produção da eólica do NE (9 colunas + as médias do dia-alvo), a capacidade SIGA do dia de emissão para o recorte e o calibrador `mondrian_median_aci_sunrise` (aquecimento 2024-10..12, não pontuado). As leituras que o texto deixou ao código estão em "Desvio do pré-registro", gravado antes de qualquer número. Os testes de vazamento do pré-registro (`tests/experiments/test_sol_twostage.py`: point-in-time, envenenamento com tolerância zero, controle vermelho permanente, modelos sem o mês pontuado, produção intacta e replay) passaram, vistos vermelhos antes e verdes depois, antes deste número.

### Verificações

- **Igualdade (item 6):** P recalculado contra `operational_d1_preds_sol_b_mnwp.parquet` (2024-10-01..2026-10-11): 17622 linhas, 0 faltantes, maior |Δq50| = 0.00e+00 MW → reproduz.
- **Horas sem `T`** (realizado presente, corte ausente) nos dias de emissão da janela: 0 (de dia: 0); nas horas pontuadas: 0. Horas pontuadas em que a retenção realizada não existe (sem `T` ou `T = 0`; Vo usa 1): 0.
- **Horas recortadas** de `T` (fora de [0, 1,5 × scale]) em toda a série: 0.
- Horas pontuadas: 7738 horas de dia em 646 dias de emissão (2025-01-01..2026-10-11; o realizado do dia-alvo de 2026-10-12 ainda não estava no arquivo do ONS), as mesmas nos cinco braços (realizado, q50 e grade densa finitos em todos).

### Portão G78

Ganho = 1 − CRPS_braço / CRPS_P (CRPS completo, 99 níveis, distribuição alinhada) ou 1 − RMSE_braço / RMSE_P do q50, IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0).

| braço | CRPS (MW) | RMSE q50 (MW) | ganho CRPS vs P | ganho RMSE vs P | CRPS 2025 | CRPS 2026 | cobertura 80 % | P(y ≤ q50) |
|---|---|---|---|---|---|---|---|---|
| P | 495.02 | 937.62 | — | — | — | — | 0.800 | 0.487 |
| V | 508.78 | 966.03 | -2.78 % [-5.18; -0.39] | -3.03 % [-5.77; -0.39] | -2.77 % [-5.56; +0.12] | -2.80 % [-6.82; +0.95] | 0.802 | 0.509 |
| Vc | 641.11 | 1218.85 | -29.51 % [-35.65; -23.39] | -30.00 % [-37.38; -23.08] | -25.91 % [-34.32; -18.73] | -33.94 % [-44.32; -25.19] | 0.796 | 0.438 |
| Vo | 295.28 | 561.86 | +40.35 % [+36.22; +43.57] | +40.08 % [+35.38; +43.92] | +41.69 % [+36.08; +46.66] | +38.71 % [+33.41; +43.15] | 0.802 | 0.358 |
| Vp | 516.81 | 983.05 | -4.40 % [-7.11; -1.75] | -4.85 % [-8.13; -1.95] | -4.05 % [-7.89; -0.14] | -4.84 % [-8.83; -1.16] | 0.799 | 0.513 |

V contra o placebo Vp: CRPS +1.55 % [-0.48; +3.62], RMSE +1.73 % [-0.61; +4.17]. Vc contra Vp: CRPS -24.05 % [-30.44; -18.10].

RMSE do q50 por ano, contra P: V 2025 -3.33 % [-6.10; -0.51], 2026 -2.71 % [-7.44; +1.52] (365 e 281 dias).

Itens de V: 1 (CRPS ≥ 2 % e IC > 0) **não vale**; 2 (RMSE do q50 com IC > 0) **não vale**; 3 (CRPS pontual > 0 em 2025 e em 2026) **não vale**; 4 (V sobre Vp com IC > 0) **não vale**; 5 (cobertura em 0,80 ± 0,03) vale; 6 (igualdade) vale.

Itens de Vc (regra "Vc sozinho"): 1 **não vale**; 2 **não vale**; 3 **não vale**; 4 (Vc sobre Vp) **não vale**; 5 vale.

**Resultado de G78:** **não vale**: a hipótese fica **descritiva**, nada é emitido, nenhuma sombra é declarada, e o rótulo máximo é "candidata a sombra" não exercida.

<!-- G78 {"holds": false, "items": {"1_crps": false, "2_rmse": false, "3_years": false, "4_placebo": false, "5_cover": true, "6_equality": true}, "vc_alone": false, "family": false} -->

### Checagem do item 6 da política (família de Holm)

Recorte 2026-01-01..2026-10-12 (281 dias, 3299 horas), V contra P: CRPS -2.80 % [-6.82; +0.95], RMSE do q50 -2.71 % [-7.44; +1.52]. Sem G78 e os dois IC > 0, `sol_twostage` não entra na família de promoção; m continua 11.

### Descritivas (não decidem)

Cobertura do intervalo de 80 % e P(y ≤ q50), horas de dia, total e por bloco de 6 h-alvo (00–05, 06–11, 12–17, 18–23):

| braço | cobertura (total; blocos) | P(y ≤ q50) (total; blocos) |
|---|---|---|
| P | 0.800; 0.862 / 0.800 / 0.798 / nan | 0.487; 0.382 / 0.480 / 0.498 / nan |
| V | 0.802; 0.878 / 0.799 / 0.803 / nan | 0.509; 0.382 / 0.515 / 0.506 / nan |
| Vc | 0.796; 0.870 / 0.795 / 0.794 / nan | 0.438; 0.415 / 0.433 / 0.443 / nan |
| Vo | 0.802; 0.886 / 0.797 / 0.804 / nan | 0.358; 0.390 / 0.317 / 0.399 / nan |
| Vp | 0.799; 0.870 / 0.796 / 0.800 / nan | 0.513; 0.382 / 0.518 / 0.513 / nan |

Ganhos por ano (CRPS; RMSE do q50), contra P:

- V: 2025 -2.77 % [-5.56; +0.12]; -3.33 % [-6.10; -0.51] — 2026 -2.80 % [-6.82; +0.95]; -2.71 % [-7.44; +1.52].
- Vc: 2025 -25.91 % [-34.32; -18.73]; -26.12 % [-36.30; -17.30] — 2026 -33.94 % [-44.32; -25.19]; -34.07 % [-46.45; -23.86].
- Vo: 2025 +41.69 % [+36.08; +46.66]; +40.42 % [+33.99; +46.41] — 2026 +38.71 % [+33.41; +43.15]; +39.70 % [+33.76; +44.46].
- Vp: 2025 -4.05 % [-7.89; -0.14]; -5.99 % [-10.84; -1.74] — 2026 -4.84 % [-8.83; -1.16]; -3.59 % [-8.01; +0.82].

Ganho de V contra P por estado de corte **realizado** na hora-alvo (`cut_frac` do arquivo):

- `cut_frac` ≤ 1 % (1873 h): CRPS -2.33 % [-5.78; +1.22], RMSE +0.80 % [-3.19; +4.49].
- `cut_frac` > 1 % (5865 h): CRPS -2.86 % [-5.26; -0.04], RMSE -3.50 % [-6.36; -0.72].

Etapa 1 contra `T` (7738 horas pontuadas com `T`): RMSE do q50 695.72 MW, CRPS de três quantis brutos (τ ∈ [0,1; 0,9], sem calibrador) 328.03 MW; para comparar, o q50 bruto de P contra `T` tem RMSE 2012.30 MW.

`r̂` contra a retenção realizada, RMSE ponderado por `T` (7738 horas, retenção realizada média 0.745): V 0.1440, Vc 0.1806, Vp 0.1487.

Importância (ganho) das 78 colunas da retenção no último ajuste de V, por grupo: calendário 26.4 %, sol previsto 19.2 %, vento previsto 16.1 %, estado do corte 38.3 %; estado do corte: `ret_d1_hour` 1.3 %, `ret_d1_day` 1.4 %, `ret_7d` 2.4 %, `ret_7d_hour` 33.3 %; as oito maiores: `ret_7d_hour` 33.3 %, `dow` 17.9 %, `nwp_ifs_wind_speed_100m_caetite` 6.4 %, `w_nwp_ifs_wind_speed_100m_caetite_day` 3.3 %, `doy_sin` 2.6 %, `doy_cos` 2.6 %, `ret_7d` 2.4 %, `nwp_icon_wind_speed_100m_juazeiro` 2.0 %.

Contra a referência forte R da H57: não há R da solar do NE em cache (`data/processed/strong_baseline/` só tem as usinas), então esta descritiva fica sem número (o pré-registro a pede só se R estiver em cache).

## Desvio do pré-registro

Escrito em 2026-10-21, **antes** de qualquer número do portão (nenhum modelo das duas etapas foi ajustado em dado real; nenhum CRPS, RMSE, cobertura ou importância foi calculado), num commit sozinho. A seção "## Pré-registro" não muda (sha256 `71f6637d0524…ef6e040`). São leituras que o texto deixou ao código, ou que ele torna impossíveis como escritas; nenhuma muda o método, as métricas, os braços ou o portão.

1. **`hol_uf` no agregado do NE.** As colunas de `CAL_COLS` vêm de `data.cut_features.calendar_features`, que pede uma UF (feriados estaduais). A solar do NE soma vários estados e o registro não fixa nenhum. Fica sem UF: só os feriados nacionais, e `hol_uf` sai igual a `hol_today` (a coluna fica, redundante). Escolher um estado seria uma escolha nova, não registrada.
2. **Grupo 3 (vento previsto).** "As colunas de NWP do quadro de produção da eólica do NE (GFS, IFS e ICON a 100 m nos sítios de produção)" são lidas como as 9 colunas `wind_speed_100m` (3 modelos × Fortaleza, Mossoró e Caetité) do quadro de produção da eólica (`operational_d1.build_frames` com os NWP de `nwp_variants.json`), com prefixo `w_`, mais as 9 médias do dia-alvo (00 a 23 h). As outras variáveis daquele quadro (radiação, nuvem, temperatura) não são vento. Caetité é sítio das duas fontes: o vento a 100 m dela também está no grupo 2 (as colunas de NWP da etapa 1), com o mesmo valor; no Vp só a cópia do grupo 3 é permutada.
3. **Vo onde a retenção realizada não existe.** O registro manda pontuar contra `y` as horas sem `T` e usar as mesmas linhas em todos os braços, mas o oráculo `y / T` não existe nessas horas nem quando `T = 0`. Nelas o Vo usa `r = 1`, o valor neutro da própria combinação (o mesmo da noite); o número dessas horas é reportado e nenhuma linha sai da pontuação. Vc e Vo passam pela mesma regra da combinação (recorte em [0, 1], `r = 1` onde `clearsky_ghi = 0`).
4. **`scale` do recorte de `T`.** `T` é uma série horária e o `scale` de produção é por dia de emissão. O recorte em [0, 1,5 · `scale`] usa, em cada hora, a mesma definição (máximo móvel de 365 dias do realizado até aquela hora, com o mínimo de horas de `data.operational`), point-in-time por construção. A normalização da etapa 1 é o `scale` do quadro de produção, como registrado.
5. **Somas do grupo 4.** Cada razão Σy / ΣT soma só as horas com `y` e `T` presentes; as "horas" do piso de 2 % são essas horas (as de dia, em `ret_d1_day` e `ret_7d`; as da mesma hora do relógio, nas horárias), e o `scale` do piso é o do dia de emissão.
6. **Teste 5 ("produção intacta e replay").** A H78a não tem sombra nem log de sombra, então o teste como escrito não tem objeto. Ele vira: o P do estudo é `operational_d1.walk_forward` bit a bit sobre o quadro de produção; rodar o estudo não altera nenhum insumo da produção; V é exatamente q(T̂) × r̂ das colunas gravadas, a entrega recalculada delas é idêntica e uma segunda execução é idêntica. O replay de um log da sombra fica para a H78b, se ela existir.
7. **Recorte em [0, capacidade] e paradas.** Como em `scripts/forecast_daily.py`: q50, intervalo e grade densa recortados em [0, capacidade SIGA da solar do NE no dia de emissão] (`data.sources.aneel_siga.ne_capacity_mw`, cache local). `config/outages.toml` só tem paradas de usinas; no agregado do NE o desconto das paradas é a identidade.
8. **CRPS do potencial (descritiva).** A etapa 1 não tem calibrador próprio; o CRPS dela contra `T` é o de três quantis brutos (`evaluation.probabilistic.crps_quantile`, τ ∈ [0,1; 0,9]).
9. **IC do CRPS.** `models.d1.block_bootstrap_skill` calcula o skill do RMSE; para o CRPS completo usa-se `night_blend.crps_block_skill`, a mesma reamostragem (bloco móvel de 7 dias, 1000 sorteios, semente 0), como na H75 e na H77.
10. **Permutação do Vp.** Sobre os dias de emissão desde 2024-04-01 (início do treino da retenção), meses em ordem, um gerador com semente 0 (`plants_obs_wind.placebo`, o mesmo da H75); a hora de um dia doador que falte no quadro (lacuna de NWP) fica NaN.
