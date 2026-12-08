# Solar do NE com a distribuição da radiação do IFS ENS (H87)

## Pré-registro

Escrito em 2026-10-24 **antes** de qualquer código de estudo e de qualquer número desta hipótese. Antes do congelamento só se fez uma leitura técnica do acesso: abrir o dataset da dynamical.org (`ecmwf-ifs-ens-forecast-15-day-0-25-degree`, snapshot `4XXF438WAASKHFG3GRVG`) e ler os metadados: a variável `downward_short_wave_radiation_flux_surface` (`short_name` `sdswrf`, W m⁻², comentário "Average flux since the previous forecast step", `step_type = avg`), a grade de prazos (3 h até 144 h), as corridas (00 UTC, 2024-04-01 a 2026-10-24, 937) e o ponto de grade mais próximo de cada sítio da solar. **Nenhum valor de radiação** do ensemble foi lido, nem comparado com a geração, com o NWP de produção ou com o Open-Meteo. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo (`scripts/shadow.py scoreboard`), com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** com a linha do ledger (item 7), antes do código. Regra do sha256 do texto: da linha `## Pré-registro` até a linha anterior a `## Resultado` ou a `## Desvio do pré-registro` (a primeira que vier, ou o fim do arquivo), sem as quebras de linha finais (`algo_gate.prereg_sha`).

O estudo tem uma só parte, **H87a**, retrospectiva e de desenvolvimento, que decide só se a variante vira **candidata a sombra**. Uma sombra prospectiva pediria a sua própria declaração e o seu próprio registro, por quem a declara (Tier 1); este estudo não declara nada.

### Origem da hipótese, e o que ela já viu

A H76 (`ne_ifs_ens.md`) mostrou, na eólica do NE, que a distribuição do vento do IFS ENS acrescenta informação à receita de produção, e declarou fora do escopo "a solar do NE (a radiação do ensemble é outro registro)". Este é esse registro. O problema que motiva: na solar do NE a cobertura ao vivo do intervalo de 80 % foi **0,519** nas 4 primeiras emissões pontuadas (H64, `solar_live_coverage.md`): três dias claros com a produção 8 a 14 % acima da mediana nas horas centrais e um dia nublado (17/10) 61 % abaixo, que o NWP determinístico e o modelo previam claro. A H64 não achou o mecanismo entre as quatro explicações que testou. Hoje o modelo da solar do NE vê a radiação só por três NWPs determinísticos (GFS, IFS 0,25° e ICON; `shortwave_radiation`, `shortwave_radiation_next`, `cloud_cover` e outras, em Juazeiro, Petrolina e Caetité). Um ensemble diz quando a nebulosidade prevista é incerta, coisa que nenhuma corrida determinística diz.

O que já foi testado perto disto, e que esta hipótese **não repete**:

- **H53** (`ne_solar_points.md`): índices regionais de GHI e nuvem dos três NWPs **determinísticos** em 12 pontos de UFV; inconclusiva. Aqui não há pontos novos (os mesmos sítios de produção) e a fonte é o **ensemble**.
- **H54** (`solar_precip_dew.md`): precipitação e ponto de orvalho dos três determinísticos; rejeitada. Aqui não entra precipitação, orvalho, nem nenhuma variável além da radiação de onda curta.
- **H76** (`ne_ifs_ens.md`): o vento do mesmo ensemble na eólica. Aqui a variável, a série e a forma de levar a hora são outras.
- **H55** (`sol_points`, sombra): pontos regionais determinísticos; muda outra parte da receita.

A nuvem total do ensemble (`total_cloud_cover_atmosphere`, `tcc`) **não** é usada: pela pesquisa de 2026-10-24 o histórico dela só começa em 2025-11-21 (não conferido aqui), o que deixaria o treino sem ela. Consequência declarada antes: o período já foi usado por muitos estudos da solar do NE (H53, H54, H55, H64, H83 a H85), então o portão G87 é **necessário, nunca suficiente**.

### Hipótese

Na solar do NE, acrescentar à receita de produção a distribuição da radiação de onda curta do IFS ENS (média, p10, p90 e desvio-padrão dos 51 membros, mais o índice de céu claro da média) nos pontos de grade dos sítios da solar reduz o erro da D+1: CRPS completo menor que o da produção, sem ser um efeito de colunas quaisquer (placebo). Mecanismo esperado: a média do ensemble é um previsor de radiação melhor que uma corrida, e a dispersão diz ao modelo quantílico quando a nebulosidade está incerta (alargar a faixa nos dias de nuvem possível, afinar nos dias claros certos).

### Série

`ne_sol` (solar agregada do NE, `ons_hourly`), alvo D+1 00 a 23 h, emissão em D 13:00 BRT. Tudo em UTC−3 (Fortaleza). A eólica e as usinas ficam **fora**. Célula única: **m = 1**, IC de 95 %.

### Dados

- **Fonte:** o dataset acima, lido com `dynamical-catalog` 1.0.1 (Icechunk, bucket público), variável `downward_short_wave_radiation_flux_surface`. Pelos metadados, o valor no prazo L é o **fluxo médio no intervalo (L − 3 h, L]**: a dynamical.org já desacumulou o campo acumulado do ECMWF, pela diferença entre dois prazos **da mesma corrida**; nenhuma informação de corrida posterior entra nessa conta. Este estudo **não** desacumula de novo.
- **Pontos:** o ponto de grade mais próximo (0,25°) de cada sítio da solar de produção (`TECH_SITES["sol"]` em `src/data/merge.py`: Juazeiro, Petrolina e Caetité, coordenadas de `src/data/locations.py`). Juazeiro (−9,41; −40,50) e Petrolina (−9,39; −40,50) caem no **mesmo** ponto (−9,50; −40,50); Caetité (−14,06; −42,48) cai em (−14,00; −42,50). As colunas são calculadas por **ponto distinto**: `juazeiro` (que representa Juazeiro e Petrolina) e `caetite`. O ponto e a distância a cada sítio vão no metadado e no log.
- **Corrida:** para a emissão de D, a corrida das **00 UTC de D** (publicada, completa, até ~05:30 BRT em 30 de 30 dias medidos, `dynamical_punctuality.md`). Nenhuma corrida posterior entra.
- **Da média por intervalo para a hora (sem informação posterior):** a hora-alvo [t, t + 1 h) (a convenção de produção: a hora começa em t; o céu claro de produção é calculado em t + 30 min) tem o prazo ℓ = t − 00 UTC de D, de 27 a 50 h. Ela recebe o valor do bloco de 3 h que a contém: b = ⌊ℓ / 3⌋, intervalo (3b, 3b + 3], gravado no prazo **3b + 3** (prazos lidos: 30, 33, …, 51 h). As três horas de um bloco recebem o mesmo valor (constante por partes). Não há interpolação no tempo: o valor é uma média de intervalo, não um instantâneo. Todos os prazos lidos são da corrida das 00 UTC de D.
- **Corrida ausente ou incompleta:** se a corrida não está listada, ou falta algum membro ou o prazo de que a hora precisa, as cinco colunas daquele ponto e hora ficam NaN (nenhuma estatística parcial; o LightGBM trata NaN nativamente); o número de dias e linhas é reportado. Nunca se usa a corrida de outro dia.
- **Download:** uma vez, para as corridas 00 UTC de 2024-04-01 a 2026-10-16, gravado em `data/raw/ifs_ens_sw/` (fora do git), um arquivo por corrida, com o `snapshot_id` do Icechunk e a data da leitura no metadado.

### As features (fixadas aqui; mudar qualquer item é outro nome e outro registro)

Para cada ponto `p` ∈ {juazeiro, caetite} e cada hora-alvo, sobre os 51 valores dos membros no bloco da hora:

1. `ens_sw_mean_p`: média (W m⁻²);
2. `ens_sw_p10_p` e 3. `ens_sw_p90_p`: quantis 0,1 e 0,9 (`numpy.quantile`, método linear);
4. `ens_sw_sd_p`: desvio-padrão (ddof = 0);
5. `ens_kc_p`: índice de céu claro da média, `ens_sw_mean_p / cs_bloco_p`, onde `cs_bloco_p` é a média, nas três horas do bloco, do céu claro de produção (`data.operational.clearsky_ghi`, Haurwitz no meio da hora) dos sítios do ponto (Juazeiro e Petrolina para `juazeiro`; Caetité para `caetite`); NaN onde `cs_bloco_p` = 0 e recortado em `CLEARSKY_INDEX_CLIP` = [0; 1,2] (a regra de `data.features.add_clearsky_index`).

São **10 colunas**. A receita fora delas é a de produção da solar do NE (`operational_d1.py`, modelo b multi-NWP, GFS + IFS + ICON), sem nenhuma outra mudança: o mesmo quadro (`operational_d1._multi_frames`), os mesmos parâmetros do LightGBM quantílico (`models.d1._PARAMS`, sem ajuste), a mesma grade de quantis, o mesmo refit mensal walk-forward com o mesmo início de treino (`NWP_TRAIN_START` = 2024-03-01; as linhas de março de 2024 ficam com as 10 colunas NaN, porque o dataset começa em 2024-04-01), o mesmo calibrador de produção da solar (`CALIBRATOR["sol"]` = `mondrian_median_aci_sunrise`) com o mesmo aquecimento (a partir de 2024-10-01), e o mesmo recorte em [0, capacidade SIGA da solar do NE no dia de emissão]. Parâmetros livres escolhidos com dados: **0**.

### Braços

Todos sobre as mesmas linhas.

- **P** = produção, recalculada pelo mesmo código do estudo, que tem de reproduzir o cache `operational_d1_preds_sol_b_mnwp.parquet` **bit a bit** (|Δ| máximo de q0.1, q0.5 e q0.9 = 0, nenhuma linha faltante); senão é defeito do estudo, o estudo para antes de calcular E, e nenhum número é lido.
- **E** = P + as 10 colunas (o braço primário).
- **Em** (descritivo) = P + só `ens_sw_mean_p` e `ens_kc_p` (4 colunas): separa "um previsor de nível melhor" da informação de dispersão.
- **Ep** (placebo) = E com as 10 colunas permutadas entre dias de emissão dentro de cada mês-calendário (`sol_twostage.placebo_days`, o de H76/H78: semente 0, as 24 horas e as 10 colunas de um dia vão juntas do dia doador), no treino e na previsão.

### H87a: retrospectiva (desenvolvimento, sem veredito)

#### Janela, linhas e métricas

Dias de emissão **2025-01-01..2026-10-12**, walk-forward com o refit mensal (nenhum ajuste vê o mês que pontua). Linhas pontuadas: as horas com realizado, q50, intervalo entregue e grade densa (99 níveis) finitos em todos os braços e **`clearsky_ghi` > 0** (a noite fica fora do score, como no placar de produção; `pit_recal.scored_rows`).

- **Primária:** ganho relativo do **CRPS completo** (99 níveis, distribuição alinhada e recortada) de E contra P, `1 − CRPS_E / CRPS_P`, IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0, a reamostragem de `night_blend.crps_block_skill`, via `algo_gate.block_skill_ci`).
- **Secundárias:** ganho do RMSE do q50 (IC 95 %, `models.d1.block_bootstrap_skill`); E contra Ep (CRPS, IC 95 %); os ganhos em 2025 e em 2026 separados; cobertura do intervalo entregue de 80 % e do intervalo bruto da grade (q10–q90); largura; P(y ≤ q50); PIT de 10 classes (desvio máximo para 0,10).
- **Descritivas (não decidem):** Em contra P e contra Ep; Ep contra P; por tercil do índice de céu claro previsto do dia (média de `ens_kc` dos dois pontos nas horas pontuadas; tercis sobre os dias pontuados): ganho de CRPS de E contra P, e de P e E a cobertura, a parcela acima do q90, a parcela abaixo do q10 e o viés `y − q50` em % da média de y; o mesmo por tercil da dispersão prevista (média de `ens_sw_sd` dos dois pontos nas horas pontuadas); a importância (ganho, somada nos três quantis) das 10 colunas no último ajuste de E; o número de dias e linhas sem corrida; o skill contra a referência forte R da H57, se R da solar do NE estiver em cache (item 4 da política).
- **Ponte com a cobertura ao vivo (descritiva, H64):** (i) nas janelas de 4 emissões consecutivas do período, a parcela com cobertura ≤ 0,519 e a cobertura média das 5 % piores janelas, em P e em E: se E não diminui essas caudas, a hipótese não explica a falha ao vivo; (ii) para as emissões ao vivo da H64 (2026-10-13 a 16, alvos 14 a 17/10), que ficam fora do quadro de treino (o cache termina em 2026-10-11), as colunas do ensemble nas horas centrais (8 a 15 h), por dia: média de `ens_kc` e os índices de céu claro do p10 e do p90 (`ens_sw_p10 / cs_bloco` e `ens_sw_p90 / cs_bloco`, mesmo recorte), para dizer se o ensemble já indicava nuvem possível em 17/10 e céu claro nos outros três dias. Nenhum modelo é ajustado nessas emissões; nenhum número delas entra no portão.

#### Portão G87 (vira candidata a sombra?)

Calculado por `scripts/experiments/ne_solar_ens.py --stage describe`, a criar depois do commit deste registro. Vale se, ao mesmo tempo:

1. **CRPS completo:** ganho de E contra P ≥ **1,0 %** (estimativa pontual) **e** limite inferior do IC 95 % > 0;
2. **Placebo:** ganho de CRPS completo de E contra Ep com limite inferior do IC 95 % > 0;
3. **Estabilidade:** estimativa pontual do ganho de CRPS de E contra P > 0 em 2025 **e** ≥ 0 em 2026 (o recorte de 2026 não foi usado para escolher nada; item 6);
4. **RMSE do q50:** ganho pontual de E contra P ≥ 0;
5. **Calibração sem piora:** cobertura do intervalo entregue de 80 % de E em **0,80 ± 0,03**, cobertura q10–q90 da grade de E com |cob − 0,80| no máximo 0,01 maior que a de P, e desvio máximo do PIT de 10 classes de E **menor ou igual** ao de P mais 0,01;
6. **Igualdade:** P reproduz o cache de produção bit a bit (acima).

Se Em passar nos itens 1 a 5 (com Em no lugar de E, e Em contra Ep no item 2) e E não, o portão **não vale** para E: só o nível é outro nome e outro registro. Se G87 vale, a variante é **candidata a sombra** `ne_sol_ens` (rótulo máximo; declarar é decisão do Tier 1, por commit à parte, com a fonte ao vivo e o seu próprio registro prospectivo). Se não vale, fica **descritiva**, nada é emitido. O resultado de G87 é gravado na seção "Resultado", por commit, antes de qualquer declaração.

#### Ressalva de fonte

O dataset é uma reconstrução da dynamical.org a partir dos arquivos abertos do ECMWF, lida depois; o que um cliente ao vivo receberia às 13:00 de D pode diferir no processamento. A pontualidade da corrida das 00 UTC já foi medida (`dynamical_punctuality.md`); a paridade com outra fonte ao vivo não é medida aqui.

### Vazamento: testes exigidos antes de qualquer número

O código só pode produzir o portão depois de passarem estes testes, todos verificados primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_ne_solar_ens.py`:

1. **Corrida e bloco certos.** Para cada dia de emissão D, as colunas vêm só da corrida das 00 UTC de D e dos prazos 30..51 h; mudar qualquer outra corrida (inclusive a das 00 UTC de D+1) ou outros prazos não muda nada; mudar o prazo 3b + 3 muda exatamente as três horas do bloco b; uma versão que lê o bloco que **termina** na hora (prazo 3⌈ℓ/3⌉ em vez de 3⌊ℓ/3⌋ + 3) ou que interpola no tempo falha.
2. **Envenenamento do futuro, tolerância zero.** Corromper o realizado e todo NWP (determinístico e ensemble) de corridas e horas posteriores ao corte de produção do primeiro dia D de um mês do recorte deve deixar as colunas e os quantis de E (brutos, intervalo e grade densa) de todos os dias de emissão até D **idênticos** (diferença zero). Envenenar a partir de D−2 deve mudá-los, para provar que o teste não é vazio.
3. **Controle vermelho permanente.** Uma versão que lê a corrida das 00 UTC de D+1 tem de ser apanhada pelo teste 2.
4. **Membro a membro e céu claro.** As estatísticas são sobre os valores dos membros (uma versão que tira o desvio da média dos membros, ou os quantis de outro eixo, falha num teste com membros sintéticos); `ens_kc` usa a média do céu claro das três horas do bloco nos sítios do ponto, é NaN com céu claro nulo e fica em [0; 1,2].
5. **Os modelos não veem o mês pontuado** e **a produção fica intacta:** o P do estudo é `operational_d1.walk_forward` bit a bit, e rodar o estudo não altera o quadro, o ensemble nem a lista de features.

### Família de Holm (política do ledger, item 6)

A incumbente equivalente é a **produção** da solar do NE (a sombra `sol_points`, H55, muda outra parte da receita). A variante só entraria na família de promoção se G87 valesse **e** E vencesse P no recorte 2026-01-01..2026-10-12 com IC 95 % de bloco de 7 dias > 0 em CRPS completo **e** em RMSE do q50 (o recorte é visto pelo portão, o que é declarado). Entrando, m passaria de 11 a 12; sem isso, fica descritiva e m continua 11. A checagem é reportada; nada é declarado por este estudo.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12, inclusive o G87; os braços Em e Ep, os recortes por ano, por tercil de céu claro e de dispersão, as janelas de 4 emissões, as colunas nas emissões ao vivo da H64 e a importância (descrevem, não decidem); qualquer variante derivada depois de ver o resultado (outros quantis, outras estatísticas, a interpolação no tempo, a desagregação pelo formato do céu claro, a nuvem total, outros pontos, os 12 pontos da H53, a corrida das 12 UTC de D−1, o AIFS ENS, o GEFS, a dispersão no calibrador, as usinas): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda a emissão de produção, a receita, o calibrador nem a faixa servida da solar do NE, nem `src/`, `config/shadow.toml`, workflows ou o site. Não declara sombra. Não aparece no site, no digest, nos endpoints nem em produto nenhum. Não reajusta nada depois de ver resultado. Não muda `config/eval_protocol.toml`.

### Fora do escopo

A eólica (H76) e as usinas (Cacimbas e Malhadinha seriam um registro seguinte, só depois deste resultado), a nuvem total do ensemble, a radiação de onda longa, a temperatura, o AIFS ENS e o GEFS, a dispersão no conformal, e a fonte ao vivo de uma eventual sombra.

### Leituras que o registro deixa ao código

- O formato dos arquivos de `data/raw/ifs_ens_sw/` e do `gate.json`, o número de leitores paralelos do download.
- Como o céu claro de produção é avaliado nas três horas de cada bloco (a mesma função, no índice horário das horas do bloco).

### Como rodar (a criar depois do commit deste registro)

```
PYTHONPATH=src:scripts python scripts/experiments/ne_solar_ens.py --stage fetch
PYTHONPATH=src:scripts python scripts/experiments/ne_solar_ens.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/ne_solar_ens.py --stage describe` em 2026-10-24. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a variante vira candidata a sombra (portão G87), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes de vazamento do pré-registro (`tests/experiments/test_ne_solar_ens.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número.

Insumos: o quadro de produção da solar do NE (`operational_d1._multi_frames`, GFS + IFS + ICON, lacunas de NWP descartadas), o realizado de `data/raw/ons/ne_sol`, o IFS ENS da dynamical.org (`ecmwf-ifs-ens-forecast-15-day-0-25-degree`, `downward_short_wave_radiation_flux_surface`, snapshot(s) 4XXF438WAASKHFG3GRVG, lido em 2026-10-24; 929 corridas 00 UTC de 2024-04-01 a 2026-10-16, 51 membros), pontos de grade juazeiro (-9.50, -40.50; juazeiro a 10.0 km, petrolina a 12.2 km); caetite (-14.00, -42.50; caetite a 7.0 km), a capacidade SIGA do dia de emissão para o recorte e o calibrador de produção (`mondrian_median_aci_sunrise`, aquecimento 2024-10..12, não pontuado).

### Verificações

- **Igualdade (item 6):** P recalculado contra `operational_d1_preds_sol_b_mnwp.parquet`: 17622 linhas, 0 faltantes, maior |Δ| (q0.1, q0.5, q0.9) = 0.00e+00 MW → reproduz.
- **Sem corrida** (as 10 colunas NaN): 0 dias de emissão na janela, 0 no treino desde 2024-04-01 (nenhum); horas pontuadas sem as colunas: 0; linhas com só parte das colunas NaN: 10446 (horas com céu claro do bloco nulo deixam só `ens_kc` NaN). As linhas de 2024-03 ficam NaN (o dataset começa em 2024-04-01).
- Horas pontuadas: 7738 em 646 dias de emissão (`clearsky_ghi` > 0; realizado, q50, intervalo e grade densa finitos nos quatro braços).

### Portão G87

CRPS completo (99 níveis, alinhado e recortado) e RMSE do q50 em MW; cobertura do intervalo entregue (calibrado e recortado) e da grade (q10–q90); P(y ≤ q50); PIT de 10 classes (desvio máximo para 0,10).

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura q10–q90 | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|---|
| P | 495.0 | 937.6 | 0,487 | 0,800 | 0,800 | 2244 | 0,0077 |
| E | 493.2 | 936.5 | 0,494 | 0,801 | 0,801 | 2255 | 0,0067 |
| Em | 495.7 | 937.8 | 0,482 | 0,800 | 0,800 | 2273 | 0,0086 |
| Ep | 496.8 | 941.4 | 0,485 | 0,799 | 0,799 | 2259 | 0,0104 |

Ganho = 1 − braço / referência, IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0):

| comparação | CRPS completo | RMSE do q50 | CRPS 2025 | CRPS 2026 | RMSE 2026 |
|---|---|---|---|---|---|
| E vs P | +0,37 % [-0,58; +1,06] | +0,12 % [-0,87; +0,96] | +0,14 % [-1,25; +1,11] | +0,65 % [-0,48; +1,72] | +0,27 % [-1,11; +1,64] |
| E vs Ep | +0,72 % [-0,19; +1,51] | +0,53 % [-0,59; +1,56] | +0,83 % [-0,57; +1,93] | +0,59 % [-0,46; +1,78] | +0,14 % [-0,93; +1,50] |
| Em vs P | -0,14 % [-0,98; +0,58] | -0,02 % [-0,92; +0,75] | -0,69 % [-1,73; +0,36] | +0,55 % [-0,35; +1,55] | +0,43 % [-0,63; +1,65] |
| Em vs Ep | +0,22 % [-0,69; +1,10] | +0,39 % [-0,54; +1,36] | -0,00 % [-1,38; +1,40] | +0,48 % [-0,31; +1,68] | +0,30 % [-0,74; +1,79] |
| Ep vs P | -0,35 % [-1,34; +0,55] | -0,41 % [-1,43; +0,47] | -0,69 % [-2,02; +0,53] | +0,06 % [-1,32; +1,12] | +0,13 % [-1,22; +1,19] |

Itens de E: 1 (CRPS de E contra P ≥ 1,0 % e IC > 0) não vale; 2 (E contra Ep com IC > 0) não vale; 3 (pontual > 0 em 2025 e ≥ 0 em 2026) vale; 4 (RMSE do q50 pontual ≥ 0) vale; 5 (cobertura entregue 0,80 ± 0,03, q10–q90 e PIT sem piora) vale; 6 (igualdade) vale.

Itens de Em (regra "só o nível", Em contra Ep no item 2): 1 não vale; 2 não vale; 3 não vale; 4 não vale; 5 vale.

**Resultado de G87:** **não vale**: a hipótese fica **descritiva**, nada é emitido, nenhuma sombra é declarada.

<!-- G87 {"holds": false, "items": {"1_crps": false, "2_placebo": false, "3_years": true, "4_rmse": true, "5_calib": true, "6_equality": true}, "em_alone": false, "family": false} -->

### Checagem do item 6 da política (família de Holm)

Recorte 2026-01-01..2026-10-12, E contra P: CRPS +0,65 % [-0,48; +1,72], RMSE do q50 +0,27 % [-1,11; +1,64]. A entrada pede G87 e os dois IC > 0; não se cumpre: seria descritiva (`family = false`); m continua 11.

### Descritivas (não decidem)

Por tercil do índice de céu claro previsto do dia (média de `ens_kc` dos dois pontos nas horas pontuadas); cortes 0,77 e 0,87. Cobertura, parcela acima do q90, abaixo do q10 e viés `y − q50` (% da média de y) do intervalo entregue:

| tercil | dias | ganho CRPS E vs P | cobertura P / E | acima P / E | abaixo P / E | viés P / E |
|---|---|---|---|---|---|---|
| baixo | 216 | +0,89 % [-0,73; +2,32] | 0,817 / 0,811 | 0,078 / 0,088 | 0,105 / 0,101 | -2,3 % / -1,6 % |
| médio | 215 | +0,78 % [-0,66; +1,96] | 0,808 / 0,813 | 0,108 / 0,106 | 0,084 / 0,081 | -0,4 % / -0,5 % |
| alto | 215 | -0,46 % [-1,75; +0,37] | 0,776 / 0,779 | 0,119 / 0,115 | 0,105 / 0,106 | -0,6 % / -1,4 % |

Por tercil da dispersão prevista do dia (média de `ens_sw_sd` dos dois pontos nas horas pontuadas); cortes 42,93 e 62,34 W/m². Cobertura, parcela acima do q90, abaixo do q10 e viés `y − q50` (% da média de y) do intervalo entregue:

| tercil | dias | ganho CRPS E vs P | cobertura P / E | acima P / E | abaixo P / E | viés P / E |
|---|---|---|---|---|---|---|
| baixo | 216 | -0,20 % [-1,61; +0,62] | 0,779 / 0,783 | 0,114 / 0,111 | 0,107 / 0,106 | -1,0 % / -1,7 % |
| médio | 215 | +0,32 % [-1,11; +1,82] | 0,805 / 0,802 | 0,097 / 0,102 | 0,098 / 0,096 | -1,0 % / -1,0 % |
| alto | 215 | +1,07 % [-0,64; +2,65] | 0,817 / 0,818 | 0,095 / 0,096 | 0,088 / 0,086 | -1,1 % / -0,7 % |

**Ponte com a cobertura ao vivo (H64), (i).** Janelas de 4 emissões consecutivas do período (643 janelas): parcela com cobertura ≤ 0,519 — P 0,9 %, E 1,4 %; cobertura média das 5 % piores — P 0,556, E 0,553; mediana — P 0,812, E 0,812.

**(ii)** As emissões ao vivo da H64 (alvos de 14 a 17/10), horas centrais 8 a 15 h, índice de céu claro do ensemble (média; p10; p90), sem modelo ajustado; compare com a tabela M3 da H64 (`kt_real` 1,051; 1,074; 0,988; 0,552 e `kt_nwp` 0,954; 0,914; 0,869; 0,865):

| emissão | `juazeiro` (média; p10; p90) | `caetite` (média; p10; p90) |
|---|---|---|
| 2026-10-13 | 1,00; 0,99; 1,00 | 1,01; 0,99; 1,03 |
| 2026-10-14 | 0,95; 0,91; 0,99 | 0,85; 0,74; 0,94 |
| 2026-10-15 | 0,94; 0,90; 0,97 | 0,78; 0,60; 0,92 |
| 2026-10-16 | 0,91; 0,86; 0,95 | 0,83; 0,72; 0,93 |

Importância (ganho, somado nos três quantis) no último ajuste de E (mês 2026-10-01, 70 colunas): as 10 colunas somam 0.5 %; a melhor delas é a 23ª; por coluna: `ens_sw_mean_juazeiro` 0.1 %, `ens_sw_p10_juazeiro` 0.0 %, `ens_sw_p90_juazeiro` 0.0 %, `ens_sw_sd_juazeiro` 0.0 %, `ens_kc_juazeiro` 0.1 %, `ens_sw_mean_caetite` 0.0 %, `ens_sw_p10_caetite` 0.0 %, `ens_sw_p90_caetite` 0.0 %, `ens_sw_sd_caetite` 0.2 %, `ens_kc_caetite` 0.0 %; as oito maiores: `same_hour_d1` 74.0 %, `clearsky_ghi` 4.5 %, `same_hour_d7` 3.4 %, `nwp_ifs_shortwave_radiation_next_juazeiro` 2.8 %, `doy_sin` 2.8 %, `nwp_icon_shortwave_radiation_next_juazeiro` 2.5 %, `nwp_shortwave_radiation_next_juazeiro` 1.8 %, `nwp_icon_shortwave_radiation_next_caetite` 1.2 %.

Contra a referência forte R da H57: não há R da solar do NE em cache (`data/processed/strong_baseline/` só tem as usinas), então esta descritiva fica sem número (o pré-registro a pede só se R estiver em cache).

## Desvio do pré-registro

Escrito em 2026-10-24, **antes** de qualquer número do portão (nenhum modelo foi ajustado com as colunas do ensemble em dado real; nenhum CRPS, RMSE, cobertura, PIT, importância ou tercil foi calculado com elas; do dado real só se viu que P reproduz o cache bit a bit, 17 622 linhas, |Δ| 0), num commit à parte. A seção "## Pré-registro" não muda (sha256 `3ac04ac8eddb…f3103f`). São leituras que o texto deixou ao código; nenhuma muda o método, as colunas, os braços ou o portão.

1. **RMSE do q50.** É o da mediana da grade densa alinhada, que por construção (`evaluation.probabilistic.dense_walk_forward`, distribuição alinhada) é o q50 entregue; é o RMSE de `pit_recal.describe_arm`, o mesmo da H83 a H85.
2. **Cobertura q10–q90 da grade.** Pela mesma construção, os níveis 0,1 e 0,9 da grade alinhada são o intervalo entregue: a cobertura q10–q90 da grade é igual à do intervalo entregue, e a condição do item 5 sobre ela fica sendo "a cobertura de E não se afasta de 0,80 mais que a de P + 0,01".
3. **Membro ausente.** Um membro ou prazo ausente propaga NaN para as cinco colunas do ponto naquela hora (média, quantis e desvio do `numpy` com NaN dão NaN); o teste `test_missing_member_leaves_the_point_nan_not_a_partial_statistic` confere isso.
4. **Céu claro do bloco.** `data.operational.clearsky_ghi` dos sítios do ponto, avaliado nas três horas do bloco (as horas de prazo 3b, 3b + 1 e 3b + 2, cada uma no seu meio, como a produção), e a média simples das três.
5. **Janelas de 4 emissões.** Sobre os dias de emissão pontuados, em ordem (um dia sem nenhuma hora pontuada não entra, e a janela pula sobre ele); cobertura da janela = horas cobertas / horas pontuadas das quatro emissões; "5 % piores" = as ⌈0,05 · n⌉ janelas de menor cobertura.
6. **Ponte (ii).** Os índices de céu claro do p10 e do p90 são calculados hora a hora (`ens_sw_p10 / cs_bloco` e `ens_sw_p90 / cs_bloco`, recorte [0; 1,2]) e depois tirada a média das horas 8 a 15; os sítios de cada ponto são os do registro.
7. **Distância ao sítio.** Só para o log e o metadado: aproximação equirretangular, em km.

## Nota de processo (2026-10-24, depois do resultado)

- **Chamadas ao Open-Meteo.** Uma conferência de igualdade feita antes do `--stage describe` (um script de rascunho que chamava `recency_weights.ne_world("sol")` e `walk_forward`, sem colunas do ensemble e sem número de acurácia) passou por `operational_d1.stage_nwp`, e `open_meteo.load_or_fetch_year` rebusca o ano corrente: foram **15 pedidos** à API de previous-runs do Open-Meteo desta máquina (GFS, IFS 0,25° e ICON × Fortaleza, Mossoró, Juazeiro, Petrolina e Caetité), às 10:53:52–10:54:26 BRT (um pedido por arquivo; os 15 arquivos foram gravados a intervalos de 1 a 5 s, sem sinal das esperas de nova tentativa do `_get_json`), que regravaram os 15 arquivos `data/raw/open_meteo/{gfs_global,ecmwf_ifs025,icon_global}/<sítio>/2026.parquet` do checkout principal. O `--stage describe` passou a ler só o cache e a recusar qualquer conexão (`ne_solar_ens.offline`, padrão de `leaf_cdf.offline`, commit f2784c1, com teste) antes de produzir o resultado acima; nenhum arquivo do Open-Meteo mudou depois das 11:00. P continua reproduzindo o cache de produção bit a bit (17 622 linhas, |Δ| 0), então o resultado não depende do que foi regravado.
- **Determinismo.** O `--stage describe` rodado duas vezes seguidas deu `gate.json` e este documento idênticos byte a byte (uma execução contra a anterior, `cmp`).
