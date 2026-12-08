# Eólicas das usinas com a distribuição do IFS ENS no ponto da usina (H86)

## Pré-registro

Escrito em 2026-10-24 (13:42 UTC) **antes** de qualquer código de estudo e de qualquer número desta hipótese. Nenhuma corrida do IFS ENS foi baixada no ponto das usinas, nenhum modelo foi ajustado com estas colunas e nenhum CRPS, RMSE, cobertura, PIT, correlação ou ganho de qualquer braço definido abaixo foi calculado. O único cálculo feito antes do congelamento é aritmético, sobre as coordenadas de `config/plants.toml` e a grade de 0,25°: o ponto de grade mais próximo da Cacimbas (−3,894; −41,032) e o da Malhadinha (−3,947; −41,123) são, os dois, (−4,00; −41,00), de modo que as duas usinas devem receber as **mesmas** quatro colunas (o código confere contra a grade do dataset e grava o ponto e a distância). Os únicos números de vento do ensemble já vistos são os da H76 (`ne_ifs_ens.md`, três sítios do NE, eólica agregada), citados abaixo. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo (`scripts/shadow.py scoreboard`), com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** (item 7), com a linha do ledger, antes do código. Regra do sha256 do texto: da linha `## Pré-registro` até a linha anterior a `## Resultado` ou a `## Desvio do pré-registro` (o que vier primeiro, ou o fim do arquivo), sem as quebras de linha finais (`algo_gate.prereg_sha`).

O estudo tem uma só parte, **H86a**, retrospectiva e de desenvolvimento, que decide só se a variante vira **candidata a sombra**. Uma sombra prospectiva pediria o seu próprio pré-registro, por quem a declara (Tier 1).

### Origem da hipótese, e o que ela já viu

A H76 mediu, só na eólica agregada do NE, que a distribuição do vento a 100 m do IFS ENS em três sítios (Fortaleza, Mossoró, Caetité) reduz o CRPS completo da D+1 em +2,04 % [+0,52; +3,71] (E contra P, IC 95 % de bloco de 7 dias) e o RMSE do q50 em +3,04 %, com o placebo nulo (−0,08 %), e declarou as usinas fora do escopo ("a Cacimbas é a candidata natural de um registro seguinte, só depois deste resultado"). A H86 é esse registro. Ela já sabe, portanto, que a fonte informa a eólica agregada: o portão abaixo é **necessário, nunca suficiente**, e o veredito só pode vir do prospectivo.

O que já foi testado perto disto, e que esta hipótese **não repete**:

- **H76** (`ne_ifs_ens.md`): as mesmas estatísticas, mas no NE agregado e em três sítios regionais. Aqui o ponto é o da usina e a série é a usina.
- **H82** (`ne_wind_combo.md`): IFS ENS + plano do ONS, só no NE.
- **H75** (`plants_obs_wind.md`): vento **medido** de D−1 nas usinas; a H86 usa só **previsão**.
- **H84** (`recency_weights.md`): mostrou que, nas usinas, uma mudança só no LightGBM chega diluída pelo peso 0,2 da mistura (Cacimbas −0,08 %, Malhadinha +0,10 %). Isso orienta o limiar abaixo.
- **`cacimbas_ifs9km.md`**: o IFS determinístico de 9 km na Cacimbas. Não é ensemble.

### Hipótese

Na Cacimbas, acrescentar ao LightGBM da receita de produção a distribuição do vento a 100 m do IFS ENS no ponto da usina (média, p10, p90 e desvio-padrão dos 51 membros) reduz o CRPS completo da previsão **entregue** (a mistura de produção) da D+1, sem que o ganho venha de colunas quaisquer (placebo) e sem piorar a Malhadinha. O mecanismo esperado é o da H76: a média do ensemble é um previsor de vento melhor que uma corrida determinística, e a dispersão diz ao modelo quantílico quando o vento está incerto.

### Séries

`cacimbas` (usina prioritária; a **única célula decisiva**, m = 1, IC de 95 %) e `malhadinha` (**controle**: nunca pode piorar). Emissão em D 13:00 BRT, alvo D+1 00 a 23 h, tudo em UTC−3 (Fortaleza).

### Dados

- **Fonte:** o dataset `ecmwf-ifs-ens-forecast-15-day-0-25-degree` da dynamical.org (Icechunk Zarr público, `dynamical-catalog` 1.0.1), o mesmo da H76, variáveis `wind_u_100m` e `wind_v_100m`. O vento de cada membro é `sqrt(u² + v²)`, membro a membro, antes de qualquer estatística.
- **Ponto:** o ponto de grade mais próximo (0,25°, latitude e longitude separadamente, como `ne_ifs_ens.nearest_points`) das coordenadas de cada usina em `config/plants.toml`. Sem vizinhança, sem interpolação espacial.
- **Corrida e prazos:** as leituras da H76, com o seu desvio do pré-registro, itens 1 a 3: para a emissão de D, a corrida das **00 UTC de D**; as horas-alvo de D+1 00..23 BRT são os prazos 27..50 h; velocidade nos prazos da grade (27, 30, …, 51 h), interpolação linear no tempo membro a membro, estatísticas sobre os 51 valores interpolados; membro ou prazo ausente deixa as quatro colunas daquela hora NaN. Nenhuma corrida posterior às 00 UTC de D entra.
- **Corrida ausente:** as colunas ficam NaN naquele dia (o LightGBM trata nativamente; o número de dias é reportado). Nunca se usa a corrida de outro dia.
- **Download:** uma vez, corridas 00 UTC de 2024-04-01 a 2026-10-12, gravadas em `data/raw/ifs_ens_plants/` (fora do git), um arquivo por corrida, com o `snapshot_id` do Icechunk, a data da leitura, o ponto de grade e a distância no metadado.

### As features (fixadas aqui; mudar qualquer item é outro nome e outro registro)

Por usina e por hora-alvo, sobre os 51 ventos interpolados no ponto da usina: `ens_mean` (média), `ens_p10` e `ens_p90` (`numpy.quantile`, método linear) e `ens_sd` (desvio-padrão, ddof = 0). **Quatro colunas.**

### Onde as colunas entram (decidido aqui, antes de qualquer número)

A receita de produção das eólicas (`plants_d1`) é: LightGBM quantílico (`WIND_PARAMS`, parada antecipada `WIND_EARLY_STOPPING`) → viés recente de 14 dias (H36/H37) → mistura **0,2 × LightGBM + 0,8 × média dos membros** (AnEn, N-HiTS, TFT; `models.d1_ensemble`) → calibrador `mondrian_median_aci` → recorte em [0, capacidade].

1. **As quatro colunas entram só no LightGBM.** Os membros são os do cache de produção (`plants_obs_wind.cached_members`, que recusa treinar), **inalterados**, e a mistura, o viés e o calibrador são os de produção.
2. **A métrica decisiva é a saída misturada entregue**, porque é ela que a produção serve e que uma sombra disputaria. O efeito chega diluído pelo peso 0,2 do LightGBM; é isso que se mede, e o limiar do portão (1,0 %, e não os 2 % da H76) foi fixado com essa diluição em mente, antes de qualquer número, como o da H84 na mesma célula.
3. **O LightGBM sozinho** (viés de 14 dias e calibrador de produção, sem a mistura) é reportado como **descritivo**: mostra o efeito sem diluição, não decide nada.
4. **Os membros neurais não são retreinados com as colunas.** As covariáveis deles são uma lista fixa (`d1_ensemble.NN_COV`): pôr o ensemble nelas muda a arquitetura dos membros (é outro modelo), e refazer o walk-forward mensal de dois membros neurais com 3 sementes cada, por usina, é caro numa máquina que também roda a emissão de produção. Isso fica **fora do escopo** e seria outro registro; reajustar o peso 0,8 da mistura também.

### Comparação justa com a produção (as mesmas linhas)

A produção treina desde `NWP_TRAIN_START` = 2024-03-01, e o dataset começa em 2024-04-01. Aqui o treino de toda variante com as colunas **só começa em 2024-04-01** (dias de emissão ≥ 2024-04-01). Para comparar com as mesmas linhas, há um braço de produção com o mesmo início:

- **P** = produção exata (treino desde 2024-03-01), recalculada pelo mesmo código, que tem de reproduzir os caches de produção (`plants_obs_wind.reproduces_caches`: o LightGBM `operational_d1_preds_plant_<id>_b_adv.parquet` e a semente `calib_seed_<id>.parquet`, |Δq50| ≤ 1e-6 MW, nenhuma linha faltante; senão é defeito do estudo e o resultado não é lido).
- **P4** = a receita de produção, sem as colunas, com o treino desde **2024-04-01**: as mesmas linhas de treino de E e Ep. É a referência do efeito das colunas.
- **E** = P4 + as quatro colunas (a variante).
- **Ep** (placebo) = E com as quatro colunas trocadas entre dias de emissão dentro de cada mês-calendário (`sol_twostage.placebo_days`, o placebo da H76: semente 0, meses em ordem, as 24 horas e as quatro colunas de um dia vêm juntas do dia doador), no treino e na previsão.

E contra P4 isola as colunas (mesmas linhas de treino, mesmo resto). E contra P é o que uma sombra enfrentaria, e P4 contra P mede o custo do mês de treino a menos (descritivo). Todos os braços pontuam nas mesmas linhas: dia de emissão em 2025-01-01..2026-10-12, `y` observado, grade densa de 99 níveis e intervalo entregue finitos em todos os braços (`pit_recal.scored_rows`).

### H86a: retrospectiva (desenvolvimento, sem veredito)

#### Janela e métricas

Dias de emissão **2025-01-01..2026-10-12**, walk-forward com o refit mensal de produção (nenhum ajuste vê o mês que pontua); o aquecimento do conformal é o de produção (desde 2024-10-01).

- **Primária:** ganho relativo do **CRPS completo** (99 níveis, distribuição alinhada, protocolo v3) da saída entregue de E contra P4, `1 − CRPS_E / CRPS_P4`, IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0; `algo_gate.block_skill_ci`, a reamostragem de `night_blend.crps_block_skill`).
- **Secundárias:** ganho do RMSE do q50 (`models.d1.block_bootstrap_skill`, IC 95 %); E contra Ep e E contra P (CRPS e RMSE); cobertura do intervalo de 80 % entregue; largura; P(y ≤ q50); desvio máximo do PIT de 10 classes; por ano.
- **Descritivas (não decidem):** P4 contra P; Ep contra P4; os mesmos ganhos com o LightGBM sozinho (sem a mistura); cobertura e P(y ≤ q50) por bloco de 6 h-alvo; o ganho por tercil da dispersão prevista (`ens_sd` médio do dia, tercis dos dias pontuados); a importância (ganho) das quatro colunas no último ajuste; o número de dias sem corrida; o skill de E contra a referência forte R da H57, se estiver em cache (item 4 da política).

#### Portão G86 (vira candidata a sombra?)

Calculado por `scripts/experiments/plants_ifs_ens.py --stage describe`, a criar depois do commit deste registro. Vale se, ao mesmo tempo:

1. **CRPS completo (Cacimbas):** ganho de E contra P4 ≥ **1,0 %** (estimativa pontual) **e** limite inferior do IC 95 % > 0;
2. **Placebo (Cacimbas):** ganho de CRPS completo de E contra Ep com limite inferior do IC 95 % > 0;
3. **Estabilidade (Cacimbas):** estimativa pontual do ganho de CRPS de E contra P4 > 0 em 2025 e em 2026 separadamente;
4. **RMSE do q50 (Cacimbas):** ganho pontual de E contra P4 ≥ 0;
5. **Contra a produção (Cacimbas):** ganho pontual de CRPS completo de E contra P ≥ 0;
6. **Calibração (Cacimbas):** cobertura do intervalo de 80 % entregue de E em **0,80 ± 0,03** e desvio máximo do PIT de 10 classes de E menor ou igual ao de P4 mais 0,01;
7. **Controle (Malhadinha):** E contra P (a produção), limite inferior do IC 95 % do ganho de CRPS completo **e** do ganho de RMSE do q50 **≥ −0,5 %**. Se o controle falha, o portão não vale;
8. **Igualdade:** P reproduz os caches de produção nas duas usinas (acima), e a receita do estudo com o início de treino 2024-03-01 e sem as colunas devolve P bit a bit.

Se G86 vale, a variante é **candidata a sombra** na Cacimbas (rótulo máximo; nada é declarado por este estudo). Se não vale, fica **descritiva**. O resultado é gravado na seção "Resultado" por commit, antes de qualquer declaração.

### Vazamento: testes exigidos antes de qualquer número

Todos vistos primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_plants_ifs_ens.py`, no padrão de `test_ne_ifs_ens.py` e `test_recency_weights.py`:

1. **Corrida certa.** Para cada dia de emissão D, as quatro colunas vêm só da corrida das 00 UTC de D e dos prazos 27..51 h; trocar os valores de qualquer outra corrida (inclusive a das 00 UTC de D+1) não muda nada.
2. **Envenenamento do futuro, tolerância zero.** Corromper o realizado e todo NWP (determinístico e ensemble) de corridas e horas posteriores ao corte de produção do primeiro dia de um mês do recorte deve deixar as colunas e os quantis de E de todos os dias de emissão até D **idênticos** (diferença zero). Envenenar a partir de D−2 deve mudá-los, para provar que o teste não é vazio.
3. **Controle vermelho permanente.** Uma versão que lê a corrida das 00 UTC de D+1 tem de ser apanhada pelo teste 2.
4. **Membro a membro.** Uma versão que calcula a velocidade da média de u e v tem de falhar num teste com membros sintéticos.
5. **Início do treino.** Nenhum ajuste de P4, E ou Ep vê uma linha com dia de emissão anterior a 2024-04-01; com o início 2024-03-01 e sem as colunas, o walk-forward do estudo é `plants_obs_wind.walk_forward` (a receita de produção) bit a bit; nenhum ajuste vê alvo do mês pontuado.
6. **Placebo.** Ep preserva, dentro de cada mês, o multiconjunto dos blocos diários das quatro colunas, muda a atribuição e é determinístico.

### Família de Holm (política do ledger, item 6)

A incumbente equivalente é a **produção** das usinas (as sombras `plants_cqr` e `plants_cutband` mudam só o calibrador). A variante só entra na família de promoção se E vencer P no recorte 2026-01-01..2026-10-12, na Cacimbas, com IC 95 % de bloco de 7 dias > 0 em CRPS completo **e** em RMSE do q50 (o recorte já foi visto por outros estudos das mesmas usinas, declarado). Entrando, m = 11 passa a 12; sem isso, fica descritiva e m não muda. Isto é relatado, não declarado: declarar é decisão do Tier 1.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12, inclusive o G86; os braços P4 contra P, Ep, o LightGBM sozinho, os recortes por ano, por bloco e por tercil de dispersão e a importância das colunas (descrevem, não decidem); qualquer variante derivada depois de ver resultado (outros pontos de grade, vizinhança ou interpolação espacial, outros quantis, só a média, a corrida das 12 UTC de D−1, o AIFS ENS, o GEFS, os membros neurais com as colunas, outro peso da mistura, a dispersão no calibrador): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda `src/`, `scripts/plants_d1.py`, a emissão, a receita, a mistura, o calibrador nem a faixa servida das usinas, nem `config/shadow.toml`. Não declara sombra e não aparece no site, no digest, nos endpoints nem em produto nenhum. Não reajusta nada depois de ver resultado. Não muda `config/eval_protocol.toml`.

### Fora do escopo

O NE agregado (H76, H82), as usinas solares, os membros neurais com as colunas do ensemble e o reajuste do peso da mistura (acima), a fonte ao vivo (a pontualidade da dynamical.org já foi medida para a H76b em `dynamical_punctuality.md`; uma sombra das usinas a herdaria, em registro próprio) e a paridade com o Open-Meteo.

### Leituras que o registro deixa ao código

- O formato dos arquivos de corrida e do `gate.json`, e o nome das saídas em `data/processed/plants_ifs_ens/`.
- O passo em que a igualdade é conferida (antes de qualquer braço com as colunas; se falhar, o estudo para).

### Como rodar (a criar depois do commit deste registro)

```
PYTHONPATH=src:scripts python scripts/experiments/plants_ifs_ens.py --stage fetch
PYTHONPATH=src:scripts python scripts/experiments/plants_ifs_ens.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/plants_ifs_ens.py --stage describe` em 2026-10-24. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a variante vira candidata a sombra (portão G86), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do pré-registro (`tests/experiments/test_plants_ifs_ens.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número. As leituras que o texto deixou ao código estão em "Desvio do pré-registro".

Insumos: o IFS ENS da dynamical.org (`ecmwf-ifs-ens-forecast-15-day-0-25-degree`, snapshot(s) 4XXF438WAASKHFG3GRVG, lido em 2026-10-24; 925 corridas 00 UTC de 2024-04-01 a 2026-10-12, 51 membros), pontos de grade Cacimbas (-4.00, -41.00; 12.2 km); Malhadinha (-4.00, -41.00; 14.9 km); o quadro de produção das usinas (`plants_obs_wind.production_frame`, série do vintage `04d5e55`), os membros do cache de produção (`plants_obs_wind.cached_members`) e o calibrador `mondrian_median_aci` (aquecimento desde 2024-10-01, não pontuado). Versões que geraram estes números: pandas 3.0.6, numpy 2.5.4, lightgbm 4.7.0.

### Verificações

- Cacimbas: 15438 horas pontuadas em 647 dias de emissão, as mesmas em todos os braços; P contra o cache de produção: LightGBM |Δq50| máx. 0.00e+00 (0 faltantes), semente 0.00e+00 (0 faltantes) → reproduz; dias sem corrida: 0 na janela, 0 no treino desde 2024-04-01; linhas com parte das colunas NaN: 0.
- Malhadinha: 15438 horas pontuadas em 647 dias de emissão, as mesmas em todos os braços; P contra o cache de produção: LightGBM |Δq50| máx. 0.00e+00 (0 faltantes), semente 0.00e+00 (0 faltantes) → reproduz; dias sem corrida: 0 na janela, 0 no treino desde 2024-04-01; linhas com parte das colunas NaN: 0.

### Braços (saída entregue; CRPS completo e RMSE da mediana da grade em MW)

Ganho = 1 − CRPS_braço / CRPS_ref (99 níveis, distribuição alinhada) ou 1 − RMSE_braço / RMSE_ref do q50, IC 95 % de bloco móvel de 7 dias (1000 sorteios, semente 0). Os braços `_L` são o LightGBM sozinho (viés de 14 dias e calibrador, sem a mistura), descritivos.

**Cacimbas**

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|---|
| P | 9.693 | 17.603 | 0,523 | 0,799 | 0,803 | 43.3 | 0,0292 |
| P4 | 9.700 | 17.613 | 0,522 | 0,800 | 0,804 | 43.3 | 0,0304 |
| E | 9.676 | 17.574 | 0,522 | 0,800 | 0,804 | 43.2 | 0,0298 |
| Ep | 9.698 | 17.613 | 0,523 | 0,800 | 0,804 | 43.3 | 0,0303 |
| P4_L | 9.961 | 18.083 | 0,513 | 0,800 | 0,804 | 44.1 | 0,0240 |
| E_L | 9.847 | 17.903 | 0,505 | 0,799 | 0,804 | 43.6 | 0,0253 |
| Ep_L | 9.943 | 18.051 | 0,514 | 0,800 | 0,804 | 44.1 | 0,0258 |

| comparação | CRPS | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2025 | RMSE 2026 |
|---|---|---|---|---|---|---|
| E vs P4 | +0,25 % [+0,11; +0,40] | +0,21 % [+0,03; +0,39] | +0,30 % [+0,07; +0,55] | +0,23 % [+0,10; +0,36] | +0,19 % [+0,02; +0,37] | +0,29 % [+0,07; +0,50] |
| E vs Ep | +0,23 % [+0,08; +0,37] | +0,12 % [-0,07; +0,32] | +0,38 % [+0,13; +0,62] | +0,22 % [+0,09; +0,37] | +0,13 % [-0,05; +0,34] | +0,37 % [+0,15; +0,58] |
| E vs P | +0,18 % [+0,03; +0,33] | +0,16 % [-0,05; +0,38] | +0,21 % [-0,02; +0,44] | +0,17 % [+0,02; +0,31] | +0,13 % [-0,07; +0,34] | +0,23 % [+0,04; +0,43] |
| P4 vs P | -0,07 % [-0,16; +0,01] | -0,05 % [-0,16; +0,07] | -0,10 % [-0,22; +0,02] | -0,06 % [-0,14; +0,01] | -0,06 % [-0,17; +0,06] | -0,06 % [-0,15; +0,03] |
| Ep vs P4 | +0,02 % [-0,04; +0,09] | +0,09 % [+0,00; +0,18] | -0,07 % [-0,17; +0,02] | +0,00 % [-0,05; +0,06] | +0,05 % [-0,02; +0,13] | -0,08 % [-0,17; +0,00] |
| E_L vs P4_L | +1,14 % [+0,48; +1,77] | +0,79 % [-0,07; +1,62] | +1,66 % [+0,69; +2,67] | +0,99 % [+0,42; +1,58] | +0,65 % [-0,11; +1,45] | +1,57 % [+0,68; +2,48] |
| E_L vs Ep_L | +0,97 % [+0,28; +1,64] | +0,23 % [-0,68; +1,19] | +2,04 % [+1,09; +3,02] | +0,82 % [+0,18; +1,48] | +0,19 % [-0,71; +1,18] | +1,87 % [+0,94; +2,82] |

**Malhadinha**

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|---|
| P | 2.663 | 4.858 | 0,534 | 0,807 | 0,807 | 11.6 | 0,0603 |
| P4 | 2.663 | 4.858 | 0,533 | 0,806 | 0,806 | 11.5 | 0,0604 |
| E | 2.658 | 4.849 | 0,533 | 0,807 | 0,807 | 11.5 | 0,0592 |
| Ep | 2.662 | 4.856 | 0,533 | 0,807 | 0,807 | 11.6 | 0,0599 |
| P4_L | 2.745 | 5.021 | 0,521 | 0,804 | 0,804 | 11.9 | 0,0518 |
| E_L | 2.727 | 4.986 | 0,519 | 0,805 | 0,805 | 11.8 | 0,0488 |
| Ep_L | 2.738 | 5.011 | 0,521 | 0,805 | 0,805 | 11.9 | 0,0489 |

| comparação | CRPS | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2025 | RMSE 2026 |
|---|---|---|---|---|---|---|
| E vs P4 | +0,20 % [+0,04; +0,36] | +0,12 % [-0,11; +0,33] | +0,32 % [+0,08; +0,60] | +0,18 % [+0,04; +0,33] | +0,09 % [-0,10; +0,27] | +0,33 % [+0,11; +0,59] |
| E vs Ep | +0,16 % [-0,02; +0,32] | +0,03 % [-0,19; +0,26] | +0,34 % [+0,12; +0,62] | +0,14 % [-0,01; +0,29] | +0,03 % [-0,15; +0,22] | +0,32 % [+0,11; +0,57] |
| E vs P | +0,20 % [+0,03; +0,36] | +0,18 % [-0,05; +0,40] | +0,24 % [-0,01; +0,51] | +0,19 % [+0,03; +0,34] | +0,16 % [-0,06; +0,38] | +0,23 % [-0,00; +0,48] |
| P4 vs P | +0,00 % [-0,10; +0,11] | +0,06 % [-0,10; +0,21] | -0,08 % [-0,18; +0,01] | +0,01 % [-0,10; +0,11] | +0,08 % [-0,07; +0,22] | -0,11 % [-0,19; -0,03] |
| Ep vs P4 | +0,04 % [-0,01; +0,12] | +0,09 % [+0,01; +0,19] | -0,02 % [-0,09; +0,03] | +0,04 % [-0,01; +0,10] | +0,05 % [-0,01; +0,13] | +0,01 % [-0,04; +0,07] |
| E_L vs P4_L | +0,64 % [-0,11; +1,41] | +0,03 % [-1,00; +1,00] | +1,54 % [+0,55; +2,75] | +0,70 % [-0,08; +1,49] | +0,05 % [-0,95; +0,96] | +1,76 % [+0,84; +2,89] |
| E_L vs Ep_L | +0,41 % [-0,43; +1,17] | -0,38 % [-1,50; +0,62] | +1,55 % [+0,61; +2,75] | +0,49 % [-0,28; +1,29] | -0,26 % [-1,29; +0,71] | +1,70 % [+0,81; +2,81] |

### Portão G86

| item | vale? |
|---|---|
| 1 CRPS de E contra P4 ≥ 1,0 % e IC > 0 | não vale |
| 2 E contra Ep com IC > 0 | vale |
| 3 ganho > 0 em 2025 e em 2026 | vale |
| 4 RMSE do q50 de E contra P4 ≥ 0 | vale |
| 5 CRPS de E contra P ≥ 0 | vale |
| 6 cobertura 0,80 ± 0,03 | vale |
| 6 PIT não pior que P4 + 0,01 | vale |
| 7 controle (Malhadinha, E contra P, limite inferior ≥ −0,5 %) | vale |
| 8 igualdade (P = caches de produção) | vale |

- Cacimbas: E contra P4, CRPS completo +0,25 % [+0,11; +0,40]; E contra Ep +0,23 % [+0,08; +0,37]; E contra P +0,18 % [+0,03; +0,33]; RMSE do q50 de E contra P4 +0,23 % [+0,10; +0,36].
- Malhadinha (controle): E contra P, CRPS +0,20 % [+0,03; +0,36], RMSE do q50 +0,19 % [+0,03; +0,34].

**Resultado de G86:** **não vale**: a variante fica **descritiva**, nada é emitido nem declarado.

<!-- G86 {"family": false, "holds": false, "items": {"1_crps": false, "2_placebo": true, "3_years": true, "4_rmse": true, "5_vs_prod": true, "6_cover": true, "6_pit": true, "7_control": true, "8_equality": true}} -->

### Família de Holm (relato)

Recorte 2026-01-01..2026-10-12, Cacimbas, E contra P (a entrada pede G86 e os dois limites inferiores, de CRPS completo e de RMSE do q50, > 0): CRPS +0,21 % [-0,02; +0,44], RMSE +0,23 % [+0,04; +0,43] → não entra na família; m continua 11 até uma declaração do Tier 1.

### Descritivas (não decidem)

Cobertura do intervalo de 80 % entregue e P(y ≤ q50) por bloco de 6 h-alvo (00–05, 06–11, 12–17, 18–23):

| usina | braço | cobertura | P(y ≤ q50) |
|---|---|---|---|
| Cacimbas | P | 0,790 / 0,794 / 0,807 / 0,806 | 0,477 / 0,529 / 0,555 / 0,533 |
| Cacimbas | P4 | 0,790 / 0,796 / 0,808 / 0,806 | 0,477 / 0,528 / 0,553 / 0,531 |
| Cacimbas | E | 0,790 / 0,794 / 0,807 / 0,807 | 0,477 / 0,531 / 0,551 / 0,530 |
| Cacimbas | Ep | 0,791 / 0,795 / 0,807 / 0,805 | 0,477 / 0,529 / 0,555 / 0,532 |
| Malhadinha | P | 0,810 / 0,796 / 0,813 / 0,809 | 0,461 / 0,590 / 0,579 / 0,505 |
| Malhadinha | P4 | 0,810 / 0,796 / 0,811 / 0,808 | 0,461 / 0,590 / 0,580 / 0,503 |
| Malhadinha | E | 0,809 / 0,798 / 0,813 / 0,808 | 0,461 / 0,588 / 0,582 / 0,501 |
| Malhadinha | Ep | 0,810 / 0,796 / 0,812 / 0,809 | 0,460 / 0,588 / 0,580 / 0,503 |

Ganho de E contra P4 por tercil da dispersão prevista, Cacimbas (`ens_sd` médio do dia; cortes 1,28, 1,56 m/s): baixa (216 dias) CRPS +0,43 % [+0,16; +0,76], RMSE +0,37 % [+0,15; +0,67]; média (215 dias) CRPS +0,21 % [-0,01; +0,41], RMSE +0,19 % [-0,02; +0,41]; alta (216 dias) CRPS +0,13 % [-0,13; +0,33], RMSE +0,15 % [-0,09; +0,34].

Importância (ganho somado nos três quantis) no último ajuste de E, Cacimbas (34 colunas): `ens_mean` 22.9 % (posição 1), `ens_p10` 13.0 % (posição 2), `ens_p90` 9.3 % (posição 4), `ens_sd` 0.1 % (posição 32).

Contra a referência forte R da H57, Cacimbas: P CRPS +6,66 % [+4,71; +8,48], RMSE +9,65 % [+7,37; +12,09]; E CRPS +6,82 % [+4,88; +8,68], RMSE +9,80 % [+7,47; +12,26].

Ganho de E contra P4 por tercil da dispersão prevista, Malhadinha (`ens_sd` médio do dia; cortes 1,28, 1,56 m/s): baixa (216 dias) CRPS +0,39 % [+0,08; +0,71], RMSE +0,27 % [+0,01; +0,59]; média (215 dias) CRPS +0,18 % [-0,08; +0,43], RMSE +0,16 % [-0,09; +0,39]; alta (216 dias) CRPS +0,07 % [-0,15; +0,29], RMSE +0,13 % [-0,06; +0,33].

Importância (ganho somado nos três quantis) no último ajuste de E, Malhadinha (34 colunas): `ens_mean` 5.7 % (posição 6), `ens_p10` 3.3 % (posição 9), `ens_p90` 13.2 % (posição 2), `ens_sd` 0.3 % (posição 31).

Contra a referência forte R da H57, Malhadinha: P CRPS +8,27 % [+5,96; +10,50], RMSE +12,66 % [+9,52; +15,30]; E CRPS +8,46 % [+6,12; +10,66], RMSE +12,82 % [+9,74; +15,45].

### Leitura (descritiva, não é veredito)

1. **O sinal existe e não é de colunas quaisquer, mas é pequeno na saída entregue.** Na Cacimbas, E ganha de P4 +0,25 % [+0,11; +0,40] de CRPS completo e +0,23 % de RMSE do q50, positivo em 2025 e em 2026, e ganha do placebo Ep +0,23 % [+0,08; +0,37]; o próprio Ep não se distingue de P4 (+0,02 %). Só o item 1 do portão falha: o ganho fica a um quarto do limiar de 1,0 %. **G86 não vale**, e a variante fica descritiva.
2. **A diluição pela mistura explica o tamanho.** O LightGBM sozinho com as colunas (E_L contra P4_L) ganha +1,14 % [+0,48; +1,77] na Cacimbas e +0,64 % [−0,11; +1,41] na Malhadinha, com o placebo também batido na Cacimbas (+0,97 % [+0,28; +1,64]). Com o peso 0,2 na mistura, sobra cerca de um quinto disso na saída entregue, como a H84 já mostrava. A média do ensemble é a coluna mais importante do último ajuste da Cacimbas (22,9 % do ganho) e o desvio-padrão quase não é usado (0,1 %). O ganho é maior nos dias de baixa dispersão.
3. **Controle e produção.** A Malhadinha não piora: E contra P +0,20 % [+0,03; +0,36] de CRPS, +0,19 % [+0,03; +0,34] de RMSE. Começar o treino em 2024-04-01 custa −0,07 % [−0,16; +0,01] (P4 contra P) na Cacimbas, e E ainda ganha de P (+0,18 % [+0,03; +0,33]). No recorte de 2026, o IC de CRPS de E contra P inclui 0 (+0,21 % [−0,02; +0,44]), então a variante não entraria na família de Holm.
4. **O que isto sugere, como hipótese nova (dado já visto):** o caminho para o ganho do ensemble nas usinas passa pelos membros neurais ou pelo peso da mistura, que este registro deixou fora do escopo, e não pela entrada só no LightGBM. Um registro desses nasceria deste resultado, e a sua estimativa a priori deveria ser o +1 % do LightGBM sozinho, não mais.

## Desvio do pré-registro

Escrito em 2026-10-24, **antes** de qualquer número do estudo (nenhum modelo foi ajustado com as colunas do ensemble em dado real; nenhum CRPS, RMSE, cobertura, PIT, importância ou ganho foi calculado; do dado real só se viu o log do download: o ponto de grade de cada usina, a distância e a lista de corridas). A seção "## Pré-registro" não muda (sha256 `fea466103258…808fb`). São leituras que o texto deixou ao código; nenhuma muda o método, os braços, as métricas ou o portão.

1. **Reuso do código da H76 e da produção.** As colunas são as de `ne_ifs_ens.member_speeds` e `ne_ifs_ens.ens_features` (as leituras 1 a 3 do desvio da H76), com o sítio trocado pelo ponto da usina; o download é `ne_ifs_ens.fetch` com os pontos das usinas (prazos 24..54 h gravados, corridas 2024-04-01..2026-10-12, um `snapshot_id` por execução, `listing.json` com o ponto e a distância). O walk-forward de todos os braços é `plants_obs_wind.walk_forward` (a receita de produção das usinas) com o início do treino trocado; as variáveis globais desses módulos são trocadas só dentro de um gerenciador de contexto e restauradas na saída (teste).
2. **Ponto de grade.** Confirmado contra a grade do dataset: as duas usinas caem em (−4,00; −41,00), a 12,2 km da Cacimbas e a 14,9 km da Malhadinha; as quatro colunas são as mesmas nas duas.
3. **Igualdade (item 8).** P é calculado pelo próprio walk-forward do estudo com o início 2024-03-01 e sem as colunas, isto é, pela função de produção; a segunda metade do item 8 vale por construção e é provada em teste contra `plants_d1.plant_walk_forward` (bit a bit). A primeira metade (`plants_obs_wind.reproduces_caches`, |Δq50| ≤ 1e-6 MW contra o cache LightGBM e a semente de calibração) é conferida **antes** de qualquer braço com as colunas; se falhar, o estudo para.
4. **Linhas pontuadas, mediana, cobertura e IC** seguem as leituras da H84 (itens 4 e 5 do seu desvio): `pit_recal.scored_rows` sobre os sete braços entregues (P, P4, E, Ep e os três `_L`), sem filtro de parada programada; a mediana é a da grade densa; a cobertura é a do intervalo entregue recortado em [0, capacidade], com a da grade ao lado; o IC de CRPS é `algo_gate.block_skill_ci` a 95 % e o de RMSE `models.d1.block_bootstrap_skill`.
5. **O LightGBM sozinho** (`_L`) é `recency_weights.deliver_plant` sem membros: `mix_with_members` sem membro devolve a linha do LightGBM corrigida pelo viés de 14 dias, e o calibrador de produção vem depois (teste).
6. **Placebo.** `sol_twostage.placebo_days` sobre todos os dias de emissão do quadro (os de 2024-03, sem corrida, trocam só entre si, dentro do mês); o mesmo quadro permutado é o de treino e o de previsão.
7. **Tercis da dispersão.** Dispersão de um dia = média de `ens_sd` nas 24 horas-alvo; cortes = tercis dessa média sobre os dias pontuados; dias sem corrida ficam fora dos tercis.
8. **Importância.** Fração do ganho somado nos três boosters quantílicos do último ajuste mensal de E (o do mês de 2026-10).
9. **Referência forte.** `plants_obs_wind.strong_reference` (H57), com o calibrador de produção sobre os quantis de R, como na H75; sem R em cache, a descritiva fica sem número.
10. **Controle e família.** O controle lê o limite inferior do IC 95 % de E contra P (CRPS completo e RMSE do q50) na Malhadinha; o relato da família de Holm lê E contra P no recorte de 2026 da Cacimbas, IC 95 %.
11. **Saídas.** `data/processed/plants_ifs_ens/gate.json` (local, fora do git); a seção "## Resultado" é gerada pelo script e gravada só se o sha256 do pré-registro confere (`algo_gate.write_result`).
12. **Só caches locais.** O `--stage describe` torna o carregador do NWP só-cache (`open_meteo.load_or_fetch_year` rebuscaria o ano corrente no Open-Meteo, proibido desta máquina) e recusa toda conexão de rede; falta de cache para o estudo (teste). Só o `--stage fetch` usa a rede, e só a dynamical.org.
