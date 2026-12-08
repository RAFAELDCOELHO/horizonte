# Eólica do NE com a distribuição do IFS ENS (H76)

## Pré-registro

Escrito em 2026-10-21 **antes** de qualquer código de estudo e de qualquer número desta hipótese. Antes do congelamento só se fez uma leitura técnica do acesso: abrir o dataset da dynamical.org, conferir a cobertura (corridas 00 UTC de 2024-04-01 a 2026-10-21, 51 membros, 0,25°), a convenção de longitude (−180..180) e o tempo de leitura de um ponto de uma corrida (cerca de 30 s); a única estatística vista foi a média de 9 prazos × 51 membros do vento a 100 m em Fortaleza numa corrida de 2026-09 (7,7 m/s), um teste de leitura. Nenhum vento do ensemble foi comparado com a geração, com o NWP de produção ou com o Open-Meteo. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo (`scripts/shadow.py scoreboard`), com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** (item 7), antes do código.

O estudo tem duas partes, registradas juntas: **H76a**, retrospectiva e de desenvolvimento, que só decide se a variante vira sombra; e **H76b**, prospectiva, a única com poder de veredito.

### Origem da hipótese, e o que ela já viu

Item 2 da pesquisa de 2026-10-21: a dynamical.org serve o histórico do ECMWF IFS ENS (51 membros, corrida 00 UTC, 0,25°, CC BY 4.0) desde 2024-04, o que permite um estudo retrospectivo do ensemble. Hoje o modelo da eólica do NE vê o vento só por três NWPs determinísticos (GFS, IFS 0,25° e ICON, `wind_speed_100m` e outras variáveis em Fortaleza, Mossoró e Caetité). O repositório arquiva os membros do Open-Meteo só desde 2026-10-12 (`data/nwp_ensembles/`, para o bloco "Cenários" do site), e nenhum modelo os usa.

O que já foi testado perto disto, e que esta hipótese **não repete**:

- **H51** (`ramp_power_curve.md`): escalar o **conformal** pela sensibilidade da curva de potência e pela dispersão entre modelos; rejeitada (Winkler +17 % a +23 %). Aqui a dispersão entra como **feature do modelo**, não no calibrador, que fica o de produção.
- **H52(b)** (`ramp_phase.md`): a dispersão dos ensembles arquivados como indicador de rampa incerta; só pré-registrada, prospectiva, sem resultado. Esta hipótese não toca nela.
- **H50** (`ne_nwp_points.md`, sombra `ne_points`): índices regionais de vento a 100 m dos três NWPs determinísticos em 18 pontos; passou no desenvolvimento e está em sombra. Aqui a referência é a produção, não a `ne_points` (ver "Família de Holm").
- **H56** (`ne_wind_ensemble.md`): o conjunto de **modelos de aprendizado** das usinas na eólica do NE; inconclusiva. Não é ensemble de NWP.
- **`ne_aifs`** (sombra): o AIFS determinístico como 4º NWP. Não é ensemble.

Consequências, declaradas antes: o período já foi usado por muitos estudos da eólica do NE, então o portão G76 é **necessário, nunca suficiente**; o veredito vem **somente** do prospectivo.

### Hipótese

Na eólica do NE, acrescentar à receita de produção a distribuição do vento a 100 m do IFS ENS (média, p10, p90 e desvio-padrão dos 51 membros) nos três sítios da eólica reduz o erro da D+1: CRPS completo menor que o da produção. O mecanismo esperado: a média do ensemble é um previsor de vento melhor que uma corrida determinística, e a dispersão diz ao modelo quantílico quando o vento está incerto, o que deve afinar a faixa nos dias fáceis e alargá-la nos difíceis.

### Série

`ne_eol` (eólica agregada do NE, `ons_hourly`), alvo D+1 00 a 23 h, emissão em D 13:00 BRT. Tudo em UTC−3 (Fortaleza). A solar e as usinas ficam **fora** (ver "Fora do escopo").

### Dados

- **Fonte:** dataset `ecmwf-ifs-ens-forecast-15-day-0-25-degree` da dynamical.org (Icechunk Zarr no bucket público `dynamical-ecmwf-ifs-ens`, lido com `dynamical-catalog` 1.0.1), variáveis `wind_u_100m` e `wind_v_100m`. O vento de cada membro é `sqrt(u² + v²)`, calculado membro a membro **antes** de qualquer estatística.
- **Pontos:** o ponto de grade mais próximo (0,25°) de cada sítio da eólica de produção (`TECH_SITES["eol"]`: Fortaleza, Mossoró e Caetité, coordenadas de `src/data/locations.py`). O ponto escolhido e a distância ao sítio são gravados no código e no log.
- **Corrida e prazo:** para a emissão de D, a corrida das **00 UTC de D** (o ECMWF a distribui por volta das 07–08 UTC, antes das 16 UTC = 13:00 BRT). As horas-alvo de D+1 00..23 BRT são os prazos de 27 a 50 h; a grade do dataset é de 3 h nesse trecho, e cada hora-alvo usa a interpolação linear no tempo, **membro a membro**, entre os dois prazos vizinhos (27..51 h). Nenhuma corrida posterior às 00 UTC de D entra.
- **Corrida ausente** no dataset para um dia de emissão: as colunas ficam NaN nesse dia (tratado nativamente pelo LightGBM; o número de dias é reportado). Nunca se usa a corrida de outro dia.
- **Download:** feito uma vez para todo o período, gravado em `data/raw/ifs_ens/` (fora do git), com o `snapshot_id` do Icechunk e a data da leitura no metadado do arquivo.

### As features (fixadas aqui; mudar qualquer item é outro nome e outro registro)

Para cada sítio `s` ∈ {fortaleza, mossoro, caetite} e cada hora-alvo, sobre os 51 ventos dos membros interpolados:

1. `ens_mean_s`: média;
2. `ens_p10_s` e 3. `ens_p90_s`: quantis 0,1 e 0,9 (`numpy.quantile`, método linear);
4. `ens_sd_s`: desvio-padrão (ddof = 0).

São 12 colunas. A receita fora delas é a de produção da eólica do NE (`operational_d1.py`, modelo b multi-NWP), sem nenhuma outra mudança: o mesmo quadro de features, os mesmos parâmetros do LightGBM quantílico (`models.d1._PARAMS`, sem ajuste), a mesma grade de quantis, o mesmo refit mensal walk-forward com o mesmo início de treino (`NWP_TRAIN_START` = 2024-03-01; as linhas de março de 2024 ficam com as 12 colunas NaN, porque o dataset começa em 2024-04-01), o mesmo calibrador (`mondrian_median_aci`) com o mesmo aquecimento e o mesmo recorte em [0, capacidade].

### H76a: retrospectiva (desenvolvimento, sem veredito)

#### Braços

- **P** = produção, recalculada pelo mesmo código do estudo, que tem de reproduzir o cache `operational_d1_preds_eol_b_mnwp.parquet` (diferença de q50 > 1e-6 MW em qualquer linha é defeito do estudo, que não é lido).
- **E** = P + as 12 colunas (a variante da sombra).
- **Em** (descritivo): P + só as 3 colunas `ens_mean_s`. Separa o efeito de "mais um previsor de vento" do efeito da distribuição.
- **Ep** (placebo): E com as 12 colunas permutadas entre dias de emissão dentro de cada mês-calendário, semente 0, a **mesma** permutação para as 12 colunas e para as 24 horas do dia, no treino e na previsão.

Mesmas linhas em todos os braços (realizado e q50 finitos em todos).

#### Janela e métricas

Dias de emissão **2025-01-01..2026-10-12**, walk-forward com o refit mensal (nenhum ajuste vê o mês que pontua).

- **Primária:** ganho relativo do **CRPS completo** (99 níveis, distribuição alinhada, a definição do protocolo v3) de E contra P, `1 − CRPS_E / CRPS_P`, IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0; a mesma reamostragem da H75 e da H77).
- **Secundária:** ganho relativo do RMSE do q50 de E contra P (`models.d1.block_bootstrap_skill`, mesmo IC).
- **Descritivas (não decidem):** os mesmos ganhos de Em e Ep contra P; os ganhos separados em 2025 e em 2026; cobertura do intervalo de 80 %, largura média do intervalo, P(y ≤ q50), por bloco de 6 h-alvo; o ganho por tercil da dispersão prevista (`ens_sd` médio dos três sítios no dia, tercis do período); a importância (ganho) das 12 colunas no último ajuste; o número de dias sem corrida; o skill de E contra a referência forte R (H57), se R estiver em cache (item 4).

#### Paridade com a fonte ao vivo (descritiva, mas condição da H76b)

A emissão ao vivo não pode depender de um dataset que só a dynamical.org mantém sem uma alternativa medida. Nos dias de emissão em que existirem as duas fontes (o arquivo do Open-Meteo `data/nwp_ensembles/`, de 2026-10-12, modelo `ecmwf_ifs025`, e a dynamical.org), calculam-se as 12 colunas pelas duas, nos mesmos sítios, horas e corrida, e reportam-se a diferença média absoluta e a correlação por coluna. **Paridade vale** se, nas colunas `ens_mean_s`, a diferença média absoluta for ≤ 0,5 m/s e a correlação ≥ 0,95, com pelo menos 7 dias de emissão em comum.

#### Portão G76 (vira sombra?)

Calculado por `scripts/experiments/ne_ifs_ens.py --stage describe`, a criar depois do commit deste registro. Vale se, ao mesmo tempo:

1. **CRPS completo:** ganho de E contra P ≥ **2 %** (estimativa pontual) **e** IC 95 % de bloco de 7 dias com limite inferior > 0;
2. **RMSE do q50:** ganho de E contra P com estimativa pontual ≥ 0;
3. **Estabilidade:** estimativa pontual do ganho de CRPS completo > 0 em 2025 e em 2026 separadamente;
4. **Placebo:** ganho de CRPS completo de E sobre Ep com IC 95 % de bloco de 7 dias com limite inferior > 0;
5. **Cobertura:** cobertura do intervalo de 80 % de E em 0,80 ± 0,03;
6. **Igualdade:** P reproduz o cache de produção (item de defeito acima).

Se Em passar nos itens 1 a 5 e E não, o portão **não vale** para E: só a média é outro nome e outro registro. Se G76 vale, `ne_ens` é declarada em `config/shadow.toml` (H76b); se não vale, a hipótese fica **descritiva**, nada é emitido, e o rótulo máximo é "candidata a sombra" não exercida. O resultado de G76 é gravado na seção "Resultado", por commit, **antes** de qualquer declaração.

#### Ressalva de fonte

O dataset é uma reconstrução da dynamical.org a partir dos arquivos do ECMWF, lida depois. Pode haver diferenças de processamento em relação ao que um cliente ao vivo receberia às 13:00 de D; a paridade acima mede parte disso. Por isso a H76a não tem poder de veredito nem pelo período nem pela fonte.

### Vazamento: testes exigidos antes de qualquer número

O código só pode produzir o portão depois de passarem estes testes, todos verificados primeiro em vermelho e depois em verde, no padrão de `test_predictions_ignore_everything_after_the_cutoff` (`tests/scripts/test_curtailment_tournament.py`):

1. **Corrida certa.** Para cada dia de emissão D, as 12 colunas vêm só da corrida das 00 UTC de D e dos prazos 27..51 h; trocar os valores de qualquer outra corrida (inclusive a das 00 UTC de D+1) não muda nada.
2. **Envenenamento do futuro, tolerância zero.** Corromper o realizado e todo NWP (determinístico e ensemble) de corridas e horas posteriores ao corte de produção do primeiro dia de um mês do recorte deve deixar as colunas e os quantis de E de todos os dias de emissão até D **idênticos** (diferença zero). Envenenar a partir de D−2 deve mudá-los, para provar que o teste não é vazio.
3. **Controle vermelho permanente.** Uma versão que lê a corrida das 00 UTC de D+1 tem de ser apanhada pelo teste 2.
4. **Membro a membro.** As estatísticas usam a velocidade de cada membro (`sqrt(u² + v²)`) e a interpolação no tempo membro a membro; uma versão que calcula a velocidade da média de u e v tem de falhar num teste com membros sintéticos.
5. **Os modelos não veem o mês pontuado** e **a produção fica intacta**: o P do estudo é `operational_d1.walk_forward` bit a bit, e rodar o estudo não altera nenhum insumo da produção.

### H76b: prospectiva (a única com poder de veredito)

Só existe se G76 valer. Nome `ne_ens` (`config/shadow.toml`, `scope = "ne"`, `techs = ["eol"]`, `primary = "crps"`), receita = E, com o mesmo refit mensal.

- **Dado ao vivo:** a corrida das 00 UTC de D lida no momento da emissão. Se a paridade valeu, a fonte é o Open-Meteo (`ecmwf_ifs025`, o mesmo cliente de `data/nwp_ensembles/`); se não valeu, a fonte é a dynamical.org, só se ela tiver a corrida de D publicada antes das 12:45 BRT em pelo menos 13 de 14 dias medidos antes do `start` (descritivo, sem número de acurácia); se nenhuma das duas condições vale, a H76b **não existe**. Sem a corrida de D na hora da emissão, não há emissão da sombra naquele dia; nunca se preenche depois e nunca se usa outra corrida. O treino usa o histórico da dynamical.org (o mesmo da H76a), o que é declarado.
- **Start:** o dia seguinte ao commit que declara a sombra (não antes de G76 estar gravado por commit).
- **Log:** write-once em `data/forecasts/shadow/ne_ens/`, com `issued_at`, a fonte, a corrida usada e as 12 colunas. Falha da sombra nunca afeta a produção.

### Família de Holm (política do ledger, item 6)

A incumbente equivalente é a **produção** da eólica do NE (as outras sombras da eólica, `ne_points`, `ne_aifs`, `ne_bias`, `ne_bias_hl`, mudam outra parte da receita; nenhuma é produção). `ne_ens` só entra na família de promoção se E vencer P no recorte 2026-01-01..2026-10-12 da H76a, com IC 95 % de bloco de 7 dias > 0 em CRPS completo **e** em RMSE do q50; o recorte já foi visto pelo portão, e isso é declarado. Entrando, a família passa de **m = 11 para m = 12**; sem isso, a sombra fica **descritiva** (`family = false`) e m continua 11.

### Comparação PRIMÁRIA

Placar `scripts/shadow.py scoreboard`, dias de emissão a partir do `start`, gravados antes da primeira hora-alvo, com as 24 horas-alvo publicadas e emissão nos dois braços. **H76-E** (eólica do NE): E contra a produção, CRPS completo diário. Teste: Diebold-Mariano com variância HAC (lag de 6 dias) e correção HLN (h = 1), `evaluation.significance.dm_test_by_day`, **Holm** sobre a família de promoção inteira na data da leitura.

**Critério de aceitação**, mecânico, n ≥ 90 dias de emissão, todos ao mesmo tempo:

1. diferença média de CRPS completo de E contra a produção < 0 e p de Holm < 0,05;
2. ganho de RMSE do q50 com estimativa pontual ≥ 0;
3. cobertura do intervalo de 80 % em 0,80 ± 0,03 e P(y ≤ q50) em 0,50 ± 0,05.

Rótulos: 1 a 3 → **candidata a promoção** (nada vira produção por este estudo; mudar a receita servida é decisão do Tier 1 e exige o gate de produção). CRPS significativamente pior (diferença > 0, p de Holm < 0,05) → **rejeitada**. Parada pelas regras de abandono → **abandonada**. O resto → **inconclusiva**. Com n < 90, nada promove.

**Data da leitura:** o 90º dia de emissão válida mais 2 dias (atraso do ONS), uma vez; desliza um dia a cada dia sem emissão válida. Ler antes não dá veredito.

### Critérios de abandono (leitura semanal, só para parar a emissão; não são veredito)

A sombra passa a `status = "retired"` (os logs ficam) se, em qualquer leitura:

1. **dados:** mais de 15 % dos dias dos últimos 30 sem emissão válida (sem a corrida de D na hora da emissão), com pelo menos 30 dias de janela;
2. **fonte:** a fonte ao vivo muda o formato, a resolução, o número de membros ou deixa de servir o vento a 100 m;
3. **acurácia:** com pelo menos 60 dias, skill de CRPS completo de E sobre a produção ≤ −3 % com limite superior do IC 95 % de bloco de 7 dias < 0;
4. **cobertura:** com pelo menos 60 dias, cobertura do intervalo de 80 % fora de 0,80 ± 0,06;
5. **suplantada ou quebrada:** a receita de produção da eólica do NE muda, a receita de E muda, ou o artefato fica sem refit além do limite de idade (`check_model_age` recusa) e o refit não é recuperado em 5 dias.

Parar não muda o que já foi emitido: a leitura final usa os dias emitidos, e com n < 90 nada promove.

### O que NÃO conta como evidência

- Qualquer métrica de 2025-01-01..2026-10-12, inclusive o portão G76, a paridade e a checagem do item 6.
- Qualquer dia anterior ao `start`, por replay ou backfill.
- Leituras com n < 90, leituras semanais e qualquer p-valor delas.
- Os braços Em e Ep, os recortes por ano, por bloco e por tercil de dispersão, e a importância das colunas: descrevem, não decidem.
- Qualquer variante derivada depois de ver resultado (outros quantis, só a dispersão, a corrida das 12 UTC de D−1, outros pontos, os 18 pontos da `ne_points`, o AIFS ENS, o GEFS, a dispersão no calibrador, a solar, as usinas): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda a emissão de produção, a receita, o calibrador nem a faixa servida da eólica do NE. Não muda o bloco "Cenários" do site nem `data/nwp_ensembles/`. Não aparece no site, no digest semanal (`scripts/weekly_digest.py`, salvo a aplicação mecânica destas regras de abandono), nos endpoints nem em produto nenhum antes do veredito. Não reajusta nada depois de ver resultado. Não muda `config/eval_protocol.toml`.

### Fora do escopo

A solar do NE (a radiação do ensemble é outro registro), as usinas (a Cacimbas é a candidata natural de um registro seguinte, só depois deste resultado), o AIFS ENS e o GEFS, a dispersão no conformal (H51), a dispersão como indicador de rampa (H52(b)) e a combinação de cenários (H79).

### Como rodar (a criar depois do commit deste registro)

```
PYTHONPATH=src:scripts python scripts/experiments/ne_ifs_ens.py --stage fetch
PYTHONPATH=src:scripts python scripts/experiments/ne_ifs_ens.py --stage describe
PYTHONPATH=src:scripts python scripts/shadow.py scoreboard
```

## Resultado

Gerado por `scripts/experiments/ne_ifs_ens.py --stage describe` em 2026-10-21. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a variante vira sombra (portão G76), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto.

Insumos: o quadro de produção da eólica do NE (`operational_d1._multi_frames`, GFS + IFS + ICON, lacunas de NWP descartadas), o realizado de `data/raw/ons/ne_eol` (até 2026-10-12 23:00:00-03:00), o IFS ENS da dynamical.org (`ecmwf-ifs-ens-forecast-15-day-0-25-degree`, snapshot(s) YQMXKJC7QXTT2W0VZY50, lido em 2026-10-21; 934 corridas 00 UTC de 2024-04-01 a 2026-10-21, prazos 24..54 h, 51 membros), pontos de grade fortaleza (-3.75, -38.50; 3.1 km); mossoro (-5.25, -37.25; 12.0 km); caetite (-14.00, -42.50; 7.0 km), a capacidade SIGA do dia de emissão para o recorte e o calibrador `mondrian_median_aci` (aquecimento 2024-10..12, não pontuado). As leituras que o texto deixou ao código estão em "Desvio do pré-registro", gravado antes de qualquer número. Os testes de vazamento do pré-registro (`tests/experiments/test_ne_ifs_ens.py`: corrida certa, envenenamento com tolerância zero, controle vermelho permanente, membro a membro, modelos sem o mês pontuado e produção intacta) passaram, vistos vermelhos antes e verdes depois, antes deste número.

### Verificações

- **Igualdade (item 6):** P recalculado contra `operational_d1_preds_eol_b_mnwp.parquet` (2024-10-01..2026-10-11): 17622 linhas, 0 faltantes, maior |Δq50| = 0.00e+00 MW → reproduz.
- **Dias sem corrida** (as 12 colunas NaN): 0 dias de emissão na janela, 0 no treino desde 2024-04-01 (nenhum); horas pontuadas sem corrida: 0; linhas com só parte das colunas NaN: 0. As linhas de 2024-03 ficam NaN (o dataset começa em 2024-04-01).
- Horas pontuadas: 15414 em 646 dias de emissão (2025-01-01..2026-10-11), as mesmas nos quatro braços (realizado, q50 e grade densa finitos em todos).

### Portão G76

Ganho = 1 − CRPS_braço / CRPS_P (CRPS completo, 99 níveis, distribuição alinhada) ou 1 − RMSE_braço / RMSE_P do q50, IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0). Cobertura, largura e P(y ≤ q50) do intervalo de 80 % calibrado e recortado.

| braço | CRPS (MW) | RMSE q50 (MW) | ganho CRPS vs P | ganho RMSE vs P | CRPS 2025 | CRPS 2026 | cobertura 80 % | largura (MW) | P(y ≤ q50) |
|---|---|---|---|---|---|---|---|---|---|
| P | 1121.7 | 2106.9 | — | — | — | — | 0.803 | 5032 | 0.614 |
| E | 1098.8 | 2042.7 | +2.04 % [+0.52; +3.71] | +3.04 % [+1.41; +4.79] | +2.47 % [+0.54; +4.87] | +1.44 % [-0.68; +3.85] | 0.805 | 4967 | 0.594 |
| Em | 1088.9 | 2030.9 | +2.92 % [+1.39; +4.61] | +3.60 % [+2.02; +5.27] | +4.62 % [+2.60; +6.83] | +0.53 % [-1.84; +2.93] | 0.803 | 4898 | 0.599 |
| Ep | 1122.6 | 2105.8 | -0.08 % [-0.84; +0.86] | +0.05 % [-0.74; +0.99] | +0.24 % [-0.87; +1.34] | -0.54 % [-1.78; +0.50] | 0.803 | 5037 | 0.614 |

E contra o placebo Ep: CRPS +2.12 % [+0.50; +3.74], RMSE +2.99 % [+1.33; +4.64]. Em contra Ep: CRPS +3.00 % [+1.31; +4.71].

RMSE do q50 por ano, E contra P: 2025 +2.59 % [+0.69; +5.11], 2026 +3.71 % [+1.76; +5.90] (365 e 281 dias).

Itens de E: 1 (CRPS ≥ 2 % e IC > 0) vale; 2 (RMSE do q50 pontual ≥ 0) vale; 3 (CRPS pontual > 0 em 2025 e em 2026) vale; 4 (E sobre Ep com IC > 0) vale; 5 (cobertura em 0,80 ± 0,03) vale; 6 (igualdade) vale.

Itens de Em (regra "só a média"): 1 vale; 2 vale; 3 vale; 4 (Em sobre Ep) vale; 5 vale.

**Resultado de G76:** **vale**: `ne_ens` pode ser declarada em `config/shadow.toml` (H76b), por commit à parte, se a fonte ao vivo cumprir a condição da H76b (paridade abaixo, ou a pontualidade da dynamical.org).

<!-- G76 {"holds": true, "items": {"1_crps": true, "2_rmse": true, "3_years": true, "4_placebo": true, "5_cover": true, "6_equality": true}, "em_alone": false, "family": false, "parity": false} -->

### Checagem do item 6 da política (família de Holm)

Recorte 2026-01-01..2026-10-12 (281 dias, 6654 horas), E contra P: CRPS +1.44 % [-0.68; +3.85], RMSE do q50 +3.71 % [+1.76; +5.90]. A entrada pede G76 e os dois IC > 0; G76 vale, mas falta o IC do CRPS > 0: `ne_ens` não entra na família de promoção (seria descritiva, `family = false`); m continua 11.

### Paridade com a fonte ao vivo (descritiva; condição da H76b)

As 12 colunas pelas duas fontes nos dias de emissão em que existem as duas: o arquivo `data/nwp_ensembles/` (`kind = forecast`, modelo `ecmwf_ifs025`, km/h → m/s; os arquivos `stitched_history` de 2026-10-12..15 não são previsões e não entram) e a dynamical.org, nos mesmos sítios e horas-alvo:

- mesma corrida (00 UTC de D): 1 dia(s) (2026-10-17; corrida(s) do arquivo 2026-10-17 00:00:00 UTC). `ens_mean_fortaleza` |Δ| 0.03 m/s, viés -0.00, r 0.997; `ens_p10_fortaleza` |Δ| 0.05 m/s, viés -0.02, r 0.993; `ens_p90_fortaleza` |Δ| 0.04 m/s, viés +0.02, r 0.989; `ens_sd_fortaleza` |Δ| 0.02 m/s, viés +0.02, r 0.995; `ens_mean_mossoro` |Δ| 0.05 m/s, viés -0.02, r 0.998; `ens_p10_mossoro` |Δ| 0.09 m/s, viés -0.05, r 0.994; `ens_p90_mossoro` |Δ| 0.08 m/s, viés +0.01, r 0.996; `ens_sd_mossoro` |Δ| 0.04 m/s, viés +0.03, r 0.976; `ens_mean_caetite` |Δ| 0.17 m/s, viés -0.14, r 0.971; `ens_p10_caetite` |Δ| 0.40 m/s, viés -0.40, r 0.837; `ens_p90_caetite` |Δ| 0.14 m/s, viés +0.05, r 0.983; `ens_sd_caetite` |Δ| 0.14 m/s, viés +0.14, r 0.846.
- outra corrida: 4 dia(s) (2026-10-18, 2026-10-19, 2026-10-20, 2026-10-21; corrida(s) do arquivo 2026-10-18 06:00:00, 2026-10-19 06:00:00, 2026-10-20 06:00:00, 2026-10-21 06:00:00 UTC). `ens_mean_fortaleza` |Δ| 0.20 m/s, viés +0.04, r 0.974; `ens_p10_fortaleza` |Δ| 0.25 m/s, viés +0.01, r 0.957; `ens_p90_fortaleza` |Δ| 0.26 m/s, viés +0.05, r 0.965; `ens_sd_fortaleza` |Δ| 0.07 m/s, viés -0.01, r 0.767; `ens_mean_mossoro` |Δ| 0.28 m/s, viés +0.09, r 0.969; `ens_p10_mossoro` |Δ| 0.33 m/s, viés -0.01, r 0.950; `ens_p90_mossoro` |Δ| 0.45 m/s, viés +0.13, r 0.950; `ens_sd_mossoro` |Δ| 0.14 m/s, viés +0.07, r 0.812; `ens_mean_caetite` |Δ| 0.23 m/s, viés -0.10, r 0.996; `ens_p10_caetite` |Δ| 0.26 m/s, viés -0.07, r 0.995; `ens_p90_caetite` |Δ| 0.31 m/s, viés -0.05, r 0.992; `ens_sd_caetite` |Δ| 0.12 m/s, viés +0.04, r 0.713.

**Paridade:** **não vale** (regra: `ens_mean_*` com |Δ| médio ≤ 0,5 m/s e r ≥ 0,95 em ≥ 7 dias de emissão com a mesma corrida; há 1). Pela H76b, sem paridade a fonte ao vivo só pode ser a dynamical.org, e só se ela publicar a corrida de D antes das 12:45 BRT em pelo menos 13 de 14 dias medidos antes do `start`; sem isso a H76b não existe. Esta medição não foi feita aqui.

### Descritivas (não decidem)

Cobertura do intervalo de 80 %, largura média (MW) e P(y ≤ q50), total e por bloco de 6 h-alvo (00–05, 06–11, 12–17, 18–23):

| braço | cobertura (total; blocos) | largura (total; blocos) | P(y ≤ q50) (total; blocos) |
|---|---|---|---|
| P | 0.803; 0.805 / 0.801 / 0.800 / 0.805 | 5032; 5125 / 5015 / 4732 / 5256 | 0.614; 0.511 / 0.717 / 0.682 / 0.545 |
| E | 0.805; 0.809 / 0.799 / 0.803 / 0.809 | 4967; 5103 / 5087 / 4610 / 5066 | 0.594; 0.493 / 0.687 / 0.664 / 0.533 |
| Em | 0.803; 0.806 / 0.801 / 0.801 / 0.805 | 4898; 4859 / 4987 / 4685 / 5061 | 0.599; 0.506 / 0.697 / 0.660 / 0.533 |
| Ep | 0.803; 0.806 / 0.802 / 0.801 / 0.803 | 5037; 5080 / 5128 / 4706 / 5233 | 0.614; 0.528 / 0.707 / 0.676 / 0.543 |

Ganhos por ano (CRPS; RMSE do q50), contra P:

- E: 2025 +2.47 % [+0.54; +4.87]; +2.59 % [+0.69; +5.11] — 2026 +1.44 % [-0.68; +3.85]; +3.71 % [+1.76; +5.90].
- Em: 2025 +4.62 % [+2.60; +6.83]; +5.03 % [+2.87; +7.32] — 2026 +0.53 % [-1.84; +2.93]; +1.58 % [-0.64; +3.90].
- Ep: 2025 +0.24 % [-0.87; +1.34]; +0.04 % [-1.13; +1.21] — 2026 -0.54 % [-1.78; +0.50]; +0.07 % [-1.13; +1.00].

Ganho de E contra P por tercil da dispersão prevista (`ens_sd` médio dos três sítios no dia; cortes 1.03 e 1.19 m/s):

- baixa (216 dias): CRPS +1.42 % [-0.93; +3.50], RMSE +3.93 % [+1.69; +6.14].
- média (215 dias): CRPS +4.12 % [+1.60; +7.03], RMSE +4.60 % [+1.81; +7.40].
- alta (215 dias): CRPS +0.48 % [-2.11; +3.25], RMSE +0.69 % [-1.91; +3.47].

Importância (ganho, somado nos três quantis) no último ajuste de E (mês 2026-10-01, 72 colunas): as 12 colunas somam 21.4 %; a melhor delas é a 2ª; por coluna: `ens_mean_fortaleza` 2.3 %, `ens_p10_fortaleza` 0.8 %, `ens_p90_fortaleza` 2.8 %, `ens_sd_fortaleza` 0.6 %, `ens_mean_mossoro` 1.5 %, `ens_p10_mossoro` 0.5 %, `ens_p90_mossoro` 3.8 %, `ens_sd_mossoro` 0.8 %, `ens_mean_caetite` 1.6 %, `ens_p10_caetite` 5.0 %, `ens_p90_caetite` 0.9 %, `ens_sd_caetite` 0.7 %; as oito maiores: `same_hour_d1` 25.9 %, `ens_p10_caetite` 5.0 %, `ens_p90_mossoro` 3.8 %, `same_hour_d7` 3.7 %, `dow` 3.6 %, `doy_sin` 3.2 %, `doy_cos` 2.9 %, `ens_p90_fortaleza` 2.8 %.

Contra a referência forte R da H57: não há R da eólica do NE em cache (`data/processed/strong_baseline/` só tem as usinas), então esta descritiva fica sem número (o pré-registro a pede só se R estiver em cache).

## Desvio do pré-registro

Escrito em 2026-10-21, **antes** de qualquer número do portão (nenhum modelo foi ajustado com as colunas do ensemble em dado real; nenhum CRPS, RMSE, cobertura, importância ou diferença entre fontes foi calculado; do dado real só se viu a cobertura do download e, no arquivo do Open-Meteo, qual corrida cada dia usou), num commit sozinho. A seção "## Pré-registro" não muda (sha256 `3e2f42926eed…db458`). São leituras que o texto deixou ao código; nenhuma muda o método, as métricas, os braços ou o portão.

1. **Ordem velocidade → interpolação.** O vento de cada membro é `sqrt(u² + v²)` nos prazos da grade (27, 30, …, 51 h); a interpolação linear no tempo, membro a membro, é feita sobre essa velocidade, e as estatísticas vêm depois, sobre os 51 valores interpolados. Interpolar u e v e só então tirar a velocidade seria outra leitura de "o vento de cada membro"; não é usada.
2. **Prazo de cada hora-alvo.** O prazo é `target_time` (UTC) − 00 UTC de D: a hora 00 de D+1 é o prazo 27 h, exatamente na grade (sem interpolação), e a hora 23 é o prazo 50 h, entre 48 e 51 h. Um prazo fora de 27..51 h ou uma corrida posterior às 00 UTC de D fazem o código parar (`LeakageError`).
3. **Corrida incompleta.** Se faltar algum membro ou algum dos prazos que a hora usa, as quatro estatísticas daquele sítio e hora ficam NaN (nenhuma estatística parcial); o número dessas linhas é reportado junto com os dias sem corrida. Corrida ausente = não listada no dataset ou com todos os valores NaN.
4. **Download.** Um único snapshot do Icechunk por execução do `--stage fetch` (o `main` na hora da leitura), gravado com a data da leitura no metadado de cada arquivo de corrida (`data/raw/ifs_ens/runs/AAAA-MM-DD.parquet`, u e v de cada membro, prazos 24..54 h, nos três pontos); a retomada não relê corrida já gravada, então arquivos de execuções diferentes podem ter snapshots diferentes, todos reportados. O ponto de grade e a distância ao sítio vão no metadado e no log.
5. **Linhas pontuadas.** As do `walk_forward` de produção na janela 2025-01-01..2026-10-12 com realizado, q50 e grade densa (99 níveis) finitos nos quatro braços; a eólica não tem filtro de horas de dia.
6. **Recorte em [0, capacidade].** Como em `scripts/forecast_daily.py`: q50, intervalo e grade densa recortados em [0, capacidade SIGA da eólica do NE no dia de emissão] (`data.sources.aneel_siga.ne_capacity_mw`, cache local), nos quatro braços; o CRPS completo usa a grade recortada, como na H78.
7. **IC do CRPS.** `models.d1.block_bootstrap_skill` calcula o skill do RMSE; para o CRPS completo usa-se `night_blend.crps_block_skill`, a mesma reamostragem (bloco móvel de 7 dias, 1000 sorteios, semente 0), como na H75, H77 e H78.
8. **Permutação do Ep.** `plants_obs_wind.placebo` (o mesmo da H75 e da H78): todos os dias de emissão do quadro (antes de 2024-04 as 12 colunas já são NaN), meses em ordem, um gerador com semente 0; as 24 horas e as 12 colunas de um dia vão juntas do dia doador; a hora de um doador que falte no quadro (lacuna de NWP) fica NaN. O mesmo quadro permutado é o de treino e o de previsão.
9. **Regra "só a média" (Em).** Os itens 1 a 5 de Em são os de E com Em no lugar de E; no item 4 a referência é o placebo registrado, Ep (não há placebo próprio de Em), como o Vc contra Vp da H78.
10. **Tercis da dispersão.** Dispersão de um dia de emissão = média de `ens_sd` dos três sítios nas 24 horas-alvo; os cortes são os tercis dessa média sobre os dias pontuados com corrida; os dias sem corrida ficam num grupo à parte.
11. **Importância.** Fração do ganho total (somado nos três boosters quantílicos) no ajuste do último mês do quadro, refeito por `operational_d1.fit_month_model`, que é o ajuste que o `walk_forward` usa naquele mês.
12. **Paridade.** "Mesma corrida" = as linhas `kind = forecast` do arquivo `data/nwp_ensembles/` cujo `run_init` é 00 UTC de D; as `stitched_history` (2026-10-12..15) não são previsões e não entram. Os dias em que o arquivo guardou outra corrida (o cliente pega a última disponível na hora da emissão, às vezes a de 06 UTC de D) são reportados à parte, como descrição, e não contam para os 7 dias. O Open-Meteo entrega km/h (dividido por 3,6) já em passo horário (a interpolação no tempo é a dele) e nas coordenadas de `src/data/locations.py`, não no ponto de grade escolhido aqui; as diferenças entre fontes incluem isso.
13. **Teste 5 ("produção intacta").** A H76a não tem sombra nem log de sombra: o teste verifica que o P do estudo é `operational_d1.walk_forward` bit a bit sobre o quadro de produção, que nenhum ajuste vê alvo do mês pontuado e que rodar o estudo não altera o quadro, o ensemble nem a lista de features. No `--stage describe`, P é recalculado e comparado ao cache **antes** de qualquer braço; se a igualdade falhar, o estudo para sem calcular E.

## Desvio da H76b: a pontualidade lida no histórico do servidor (2026-10-22)

Escrito **depois** de G76 (gravado em 17ee3e6 e no ledger), e **antes** de declarar `ne_ens` em `config/shadow.toml`. Não muda método, colunas, portão, critério de aceitação, família (`family = false`, pelo item 6) nem data de leitura. Muda só **como** foi medida a condição da fonte ao vivo da H76b.

1. **O que o registro diz.** Sem paridade, a fonte ao vivo é a dynamical.org só se ela tiver a corrida de D publicada antes das 12:45 BRT em pelo menos 13 de 14 dias medidos antes do `start`. O registro supunha uma sondagem diária, começando agora.
2. **O que foi feito.** Para cada dia, a hora de publicação foi lida no histórico de commits do próprio Icechunk da dynamical.org (`written_at` do servidor). Valeu o primeiro commit `Update at` cujo snapshot já tem a corrida das 00 UTC de D completa (51 membros, prazos 24..54 h, os três pontos, sem NaN). Script: `scripts/experiments/dynamical_punctuality.py` (6c65b03). Resultado: `docs/results/dynamical_punctuality.md`, completa até 05:22 BRT em **30 de 30** dias (2026-09-22..10-21), **14 de 14** nos 14 dias antes do `start`.
3. **Por que é aceitável.** A medida é anterior ao `start` (o `start` é o dia seguinte a este commit), como o registro pede. Os carimbos são do servidor, e a medição não os altera. A condição é de pontualidade, não de acurácia: nenhum número de CRPS, RMSE ou cobertura entra nela, e por isso ela não pode ter sido escolhida pelo resultado de G76. A folga (cerca de 7 h 20 min antes do prazo) torna a conclusão insensível à diferença entre "publicado" e "completo no primeiro commit".
4. **Consequência.** A condição da H76b vale pela via da dynamical.org: `ne_ens` pode ser declarada, descritiva (`family = false`, m continua 11). A fonte ao vivo é a dynamical.org (a corrida das 00 UTC de D, lida na hora da emissão). Sem essa corrida completa na hora, não há emissão naquele dia.
