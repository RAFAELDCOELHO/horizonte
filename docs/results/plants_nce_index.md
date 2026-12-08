# Eólicas das usinas: um índice regional de vento a 100 m do norte do Ceará pelo IFS ENS (H116)

## Pré-registro

Escrito em 2026-10-25 (14:48 UTC) **antes** de qualquer código de estudo e de qualquer número desta hipótese. Antes do congelamento só se fez leitura de código e de documentos: `docs/results/plants_ifs_ens.md` (H86, com o resultado), `docs/results/plants_ne_feature.md` (H114, com o resultado), as linhas H86, H99, H106, H110 e H114 do ledger, `scripts/experiments/plants_ifs_ens.py`, `ne_ifs_ens.py` (`fetch`, `_read_run`, `member_speeds`, `ens_features`), `plants_ne_feature.py`, `plants_obs_wind.walk_forward`, `sol_twostage.placebo_days` e os testes `tests/experiments/test_plants_ifs_ens.py` e `test_plants_ne_feature.py`. Da dynamical.org só se leram os metadados do dataset (snapshot `KEMK2NN6C7NMRGJGPYJ0`: dimensões, blocos de 32 × 32 pontos e a presença exata das latitudes e longitudes abaixo na grade de 0,25°); nenhum valor de vento dos pontos novos foi baixado nem lido. Nenhuma coluna nova foi posta no quadro das usinas, nenhum modelo foi ajustado e nenhum número de nenhum braço abaixo existe. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo, com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** com a linha do ledger (item 7), antes do código. Regra do sha256 do texto: da linha `## Pré-registro` até a linha anterior à primeira linha que começa por `## Resultado` ou por `## Desvio do pré-registro` (ou o fim do arquivo), sem as quebras de linha finais (`algo_gate.prereg_sha`).

O estudo tem uma só parte, **H116a**, retrospectiva e de desenvolvimento, que decide só se a variante vira **candidata a sombra** na Cacimbas. Este estudo não declara nada.

### Origem da hipótese, e o que ela já viu

- **H106** (`plants_points.md`): os 9 índices regionais da H50 no LightGBM das usinas não ajudaram (−0,05 % na saída entregue); as três regiões dos índices não cobrem o norte do Ceará, onde ficam a Cacimbas (−3,894; −41,032) e a Malhadinha (−3,947; −41,123), na serra da Ibiapaba.
- **H86** (`plants_ifs_ens.md`): o IFS ENS num ponto só, o de grade mais próximo das duas usinas (−4,00; −41,00), deu no LightGBM sozinho +1,14 % e na saída entregue +0,25 % contra P4 (+0,18 % contra P), diluído pela mistura; o portão G86 pedia ≥ 1,0 % e falhou.
- **H99** (`plants_ens_mos.md`): a curva de potência membro a membro num ponto único apontou a falta de coerência espacial.
- **H114** (`plants_ne_feature.md`): a previsão da eólica do NE (um resumo sinótico de toda a região, não do norte do Ceará) no LightGBM: +0,03 % na saída entregue.

O que essas quatro deixaram em aberto: um índice **regional próprio** do norte do Ceará (serra e litoral), que mede o estado do alísio na escala da região em vez de num ponto. Consequência, declarada antes: o período foi usado por muitos estudos das usinas e a H86 já viu o mesmo dataset no ponto das usinas; o portão G116 é **necessário, nunca suficiente**.

### Como a diluição é tratada (decidido aqui, antes de qualquer número)

As três colunas do índice entram **só no LightGBM** da receita das usinas, e a saída **entregue** com a mistura de produção **inalterada** (w = 0,8: 0,2 × LightGBM + 0,8 × membros AnEn, N-HiTS e TFT do cache de produção, viés de 14 dias, calibrador `mondrian_median_aci`) é a **primária**. Nenhum peso é escolhido com dados e não há etapa depois da mistura. Justificativa: na H106 o peso escolhido mês a mês perseguiu ruído (o peso sozinho piorou, −0,09 %); na H110 uma etapa depois da mistura só acrescentou ruído (−2,59 %, e a Malhadinha −3,75 %); na H99 o peso numa janela fixa também foi escolhido com dados. Aceita-se o custo: se o LightGBM ganha g, a saída entregue ganha da ordem de 0,2 g, e o portão pode falhar por falta de poder mesmo com um efeito real. O LightGBM sozinho (`_L`) é **descritivo**: mede o teto e a diluição, não decide. O limiar do item 1 é só IC > 0 (sem ganho mínimo), porque é a saída entregue que se mede.

### Hipótese

Na Cacimbas, pôr no LightGBM da receita das usinas um índice regional do vento a 100 m do norte do Ceará, tirado da média dos 51 membros do ECMWF IFS ENS em 12 pontos de grade da Ibiapaba e do litoral de Camocim a Acaraú (média regional, desvio-padrão regional e gradiente litoral–serra), reduz o CRPS completo da previsão entregue da D+1 contra a produção; o ganho vem do índice do próprio dia (placebo de outro dia do mesmo mês) e a Malhadinha não piora.

### Séries

`cacimbas` (usina prioritária; **única célula decisiva**, m = 1, IC de 95 %, os dois ICs do portão ao mesmo tempo, interseção-união) e `malhadinha` (**controle**: nunca pode piorar). Emissão em D 13:00 BRT, alvo D+1 00 a 23 h, tudo em UTC−3.

### Dados

- **Fonte:** o dataset `ecmwf-ifs-ens-forecast-15-day-0-25-degree` da dynamical.org (Icechunk Zarr público), o mesmo da H76 e da H86, variáveis `wind_u_100m` e `wind_v_100m`. O vento de cada membro é `sqrt(u² + v²)`, membro a membro, antes de qualquer estatística.
- **A grade (fixada aqui; 12 pontos de 0,25°, latitude e longitude exatas da grade, sem interpolação espacial):**

| id | grupo | latitude | longitude | referência |
|---|---|---|---|---|
| S1 | serra | −3,50 | −41,00 | Viçosa do Ceará |
| S2 | serra | −3,50 | −40,75 | encosta leste da Ibiapaba, norte |
| S3 | serra | −3,75 | −41,00 | Tianguá |
| S4 | serra | −3,75 | −40,75 | Ubajara, encosta leste |
| S5 | serra | −4,00 | −41,00 | ponto da H86 (Cacimbas, Malhadinha, São Benedito) |
| S6 | serra | −4,00 | −40,75 | Guaraciaba do Norte, encosta leste |
| L1 | litoral | −2,75 | −40,75 | costa de Camocim (linha da costa, ponto misto terra-mar) |
| L2 | litoral | −2,75 | −40,50 | Jericoacoara (linha da costa) |
| L3 | litoral | −2,75 | −40,25 | costa de Cruz (linha da costa) |
| L4 | litoral | −3,00 | −40,75 | Camocim, interior próximo |
| L5 | litoral | −3,00 | −40,50 | Jijoca, interior próximo |
| L6 | litoral | −3,00 | −40,25 | Acaraú, interior próximo |

  Um ponto que não esteja exatamente na grade do dataset faz o download parar.
- **Corrida e prazos:** as leituras da H76 e da H86 (`ne_ifs_ens.member_speeds` e `ens_features`): para a emissão de D, a corrida das **00 UTC de D**; as horas-alvo de D+1 00..23 BRT são os prazos 27..50 h; velocidade nos prazos da grade (27, 30, …, 51 h), interpolação linear no tempo membro a membro; m_k = média dos 51 ventos interpolados no ponto k (um membro ou prazo ausente deixa m_k daquela hora NaN). Nenhuma corrida posterior às 00 UTC de D entra.
- **Corrida ausente:** as colunas ficam NaN naquele dia (o LightGBM trata nativamente; o número de dias é reportado). Nunca se usa a corrida de outro dia.
- **Download:** uma vez, corridas 00 UTC de 2024-04-01 a 2026-10-12, os 12 pontos, prazos 24..54 h gravados, em `data/raw/ifs_ens_nce/` do checkout principal (fora do git), um arquivo por corrida, com o `snapshot_id` do Icechunk, a data da leitura e os pontos no metadado; o sha256 de cada arquivo vai para um manifesto ao lado, e o sha256 do manifesto e o(s) snapshot(s) vão para o resultado. O Open-Meteo nunca é chamado (`NEML_NWP_OFFLINE=1`, conexões recusadas na etapa de descrição).

### As colunas (fixadas aqui; mudar qualquer item é outro nome e outro registro)

Por hora-alvo, sobre os 12 valores m_k (m/s):

- `nce_mean` = média de m_k nos 12 pontos;
- `nce_sd` = desvio-padrão de m_k nos 12 pontos (ddof = 0);
- `nce_grad` = média de m_k nos 6 pontos do litoral (L1..L6) menos a média nos 6 da serra (S1..S6).

Se algum m_k da hora for NaN, as três colunas da hora são NaN. **Três colunas**, nenhuma estatística entre membros (a dispersão do ensemble foi a H86).

### Braços (por usina)

O treino de todos os braços começa em `NWP_TRAIN_START` = 2024-03-01, o da produção; o dataset começa em 2024-04-01, então as linhas de treino de março de 2024 têm as colunas NaN (o LightGBM trata nativamente, como as sete primeiras linhas-mês da H114). **Não há braço P4**: o início do treino não muda, e R contra P é ao mesmo tempo o efeito isolado das colunas e o que uma sombra enfrentaria.

- **P** = produção exata (LightGBM de produção, w = 0,8). Tem de reproduzir os caches de produção (`plants_obs_wind.reproduces_caches`: o LightGBM e a semente do calibrador, |Δ| ≤ 1e-6 MW, nenhuma linha faltante), senão o estudo para antes de qualquer braço com colunas.
- **R** (primário) = P + `nce_mean`, `nce_sd`, `nce_grad` no LightGBM (a mesma walk-forward de produção: refit mensal, `WIND_PARAMS`, parada antecipada da receita), mistura de produção w = 0,8.
- **Rp** (placebo, a regra da H90) = R com as 3 colunas de cada dia de emissão tiradas de **outro dia de emissão do mesmo mês**, mesma hora (`sol_twostage.placebo_days`, semente 0, uma permutação para as 3 colunas e as 24 horas), no treino e na previsão, mistura w = 0,8.
- **E** (descritivo) = P + as 4 colunas da H86 no ponto da usina (`plants_ifs_ens.plant_features` sobre `data/raw/ifs_ens_plants/`, já baixado), o mesmo início de treino de R, mistura w = 0,8. Serve para ler se o índice regional traz algo além do ponto único; não decide.
- **Descritivos sem a mistura:** P_L, R_L, Rp_L e E_L (o LightGBM sozinho, com viés de 14 dias e calibrador).

### H116a: retrospectiva (desenvolvimento, sem veredito)

#### Janela, linhas e métricas

Dias de emissão **2025-01-01..2026-10-12**; linhas pontuadas: `pit_recal.scored_rows` sobre todos os braços entregues (realizado, grade densa de 99 níveis e intervalo entregue finitos em todos), como na H106 e na H114.

- **Primária:** ganho relativo do **CRPS completo** da saída entregue de R contra P na Cacimbas, `1 − CRPS_R / CRPS_P`, IC 95 % de bloco móvel de 7 dias (`algo_gate.block_skill_ci`, 1000 sorteios, semente 0).
- **Secundárias:** R contra Rp; o RMSE da mediana da grade densa; por ano; cobertura do intervalo entregue de 80 %; P(y ≤ q50); desvio máximo do PIT de 10 classes.
- **Descritivas (não decidem):** Rp contra P; R contra E e E contra P; R_L contra P_L, contra Rp_L e contra E_L; a importância (ganho) das 3 colunas no último ajuste de R; a fração de NaN e os dias sem corrida; NMAE e NRMSE em % da capacidade de P, R, Rp e do ONS `prev`/`prog` (`standard_metrics.plant_ons`, como em `plants_points.standard`), em todas as horas, com corte e sem corte (corte do ONS > 1 % da capacidade, estratificação depois do fato), com as diferenças R − P, R − prev, R − prog e P − prog.

#### Portão G116 (vira candidata a sombra?)

Calculado por `scripts/experiments/plants_nce_index.py --stage describe`, a criar depois do commit deste registro. Vale se, ao mesmo tempo:

1. **CRPS completo (Cacimbas):** ganho de R contra P com limite inferior do IC 95 % > 0;
2. **Placebo (Cacimbas):** ganho de CRPS completo de R contra Rp com limite inferior do IC 95 % > 0;
3. **2026, item 6 da política (Cacimbas):** estimativa pontual do ganho de CRPS completo de R contra P em 2026-01-01..2026-10-12 ≥ 0;
4. **RMSE (Cacimbas):** ganho pontual do RMSE da mediana de R contra P ≥ 0;
5. **Calibração (Cacimbas):** cobertura do intervalo entregue de 80 % de R em **0,80 ± 0,03**;
6. **Controle (Malhadinha), nunca piorar:** R da Malhadinha contra a P da Malhadinha, limite inferior do IC 95 % do ganho de CRPS completo **e** do ganho de RMSE da mediana **≥ −0,5 %**;
7. **Igualdade e insumo:** P reproduz os caches de produção nas duas usinas; os 12 pontos baixados são exatamente os da tabela; cada coluna tem ≤ 3 % de NaN nas linhas pontuadas.

Se G116 vale, a variante R é **candidata a sombra** `plants_nce` na Cacimbas (rótulo máximo; nada é declarado por este estudo; declarar exige a leitura ao vivo dos 12 pontos, cuja pontualidade é a da H76b em `dynamical_punctuality.md`, em registro próprio). Se não vale, fica **descritiva**.

### Vazamento: testes exigidos antes de qualquer número

Todos vistos primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_plants_nce_index.py`, em mundos sintéticos (o mundo da H86):

1. **Corrida certa.** As 3 colunas de D vêm só da corrida das 00 UTC de D e dos prazos 27..51 h; mudar qualquer outra corrida (inclusive a das 00 UTC de D+1) não muda nada; ler uma corrida posterior às 00 UTC de D levanta erro.
2. **O índice, à mão.** Com membros sintéticos de média conhecida em cada ponto, `nce_mean`, `nce_sd` e `nce_grad` são os valores calculados à mão; um ddof = 1, um gradiente com o sinal trocado, a velocidade da média de u e v no lugar da média das velocidades e um ponto trocado de grupo são apanhados; um ponto NaN deixa as 3 colunas NaN.
3. **Envenenamento do futuro, tolerância zero.** Corromper o realizado posterior a `obs_cutoff(D)`, o NWP determinístico dos dias de emissão > D e as corridas do ensemble posteriores às 00 UTC de D (para +300 e para −300 m/s em u e v) deixa as colunas e os quantis de R (crus, entregues, intervalo e grade densa) de todos os dias de emissão ≤ D **idênticos**; corromper a partir de D−2 os muda.
4. **Controle vermelho permanente:** uma versão que lê a corrida das 00 UTC de D+1 e uma walk-forward que treina com os alvos do próprio mês são apanhadas pelo item 3.
5. **O placebo** move só as 3 colunas, por dias inteiros do mesmo mês.
6. **A produção fica intacta:** P é a walk-forward de produção das usinas bit a bit; nenhum ajuste vê um alvo do mês pontuado; o ajuste de R tem as 3 colunas; os globais dos módulos reaproveitados voltam ao que eram.
7. **O portão** vale só quando todos os itens valem.

### Família de Holm (política do ledger, item 6)

A incumbente equivalente é a **produção** das usinas. R só entraria na família de promoção se G116 valesse **e** vencesse P no recorte 2026-01-01..2026-10-12, na Cacimbas, com IC 95 % > 0 em CRPS completo **e** em RMSE da mediana. Relatado, não declarado.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12, inclusive o G116; os descritivos (E, os `_L`, Rp contra P, a importância, as métricas padrão); qualquer variante derivada depois de ver o resultado (outros pontos ou outra divisão em grupos, outra estatística, estatísticas entre membros, a corrida das 12 UTC de D−1, o AIFS ENS, o GEFS, as colunas da H86 junto com as do índice, as colunas nos membros neurais, outro peso da mistura, uma etapa depois da mistura, a solar): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda `src/`, `scripts/plants_d1.py`, `scripts/shadow*.py`, `train_shadow.py`, os workflows, a emissão, a receita, a mistura, o calibrador nem a faixa servida das usinas, nem `config/`. Não declara sombra e não aparece no site, no digest, nos endpoints nem em produto nenhum. Não chama o Open-Meteo. Não reajusta nada depois de ver resultado.

### Leituras que o registro deixa ao código

- O formato dos arquivos de corrida, do manifesto e do `gate.json`, e o nome das saídas em `data/processed/plants_nce_index/`.
- O passo em que a igualdade é conferida (antes de qualquer braço com as colunas; se falhar, o estudo para).

### Como rodar (a criar depois do commit deste registro)

```
PYTHONPATH=src:scripts:scripts/experiments nice -n 15 python scripts/experiments/plants_nce_index.py --stage fetch
NEML_NWP_OFFLINE=1 OMP_NUM_THREADS=3 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 python scripts/experiments/plants_nce_index.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/plants_nce_index.py --stage describe` em 2026-10-25. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a variante vira candidata a sombra (portão G116), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do pré-registro (`tests/experiments/test_plants_nce_index.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número.

Insumos: o IFS ENS da dynamical.org (`ecmwf-ifs-ens-forecast-15-day-0-25-degree`, snapshot(s) KEMK2NN6C7NMRGJGPYJ0, lido em 2026-10-25; 925 corridas 00 UTC de 2024-04-01 a 2026-10-12, 51 membros) nos 12 pontos do registro, em `data/raw/ifs_ens_nce/` (manifesto sha256 `7fe0963acf769781a97251cf467550453e1315a353762d84d59feaf94198f5bc`); para o braço E, as corridas da H86 em `data/raw/ifs_ens_plants/` (925 corridas, snapshot(s) 4XXF438WAASKHFG3GRVG); o quadro de produção das usinas (`plants_obs_wind.production_frame`), os membros do cache de produção (`plants_obs_wind.cached_members`), o calibrador `mondrian_median_aci` e o cache do ONS de `ons_compare` (métricas padrão). Rede recusada (`NEML_NWP_OFFLINE=1`, `plants_ifs_ens.offline`). Versões: pandas 3.0.6, numpy 2.5.4, lightgbm 4.7.0. Load médio no início e no fim: [[4.79, 6.39, 8.41], [26.6, 29.38, 30.96]].

### Verificações

- Cacimbas: 15438 horas pontuadas em 647 dias, as mesmas em todos os braços; P contra os caches de produção → reproduz ({"lgbm": {"rows": 17646, "missing": 0, "max_abs": 0.0}, "seed": {"rows": 17646, "missing": 0, "max_abs": 0.0}}); os 12 pontos baixados são os do registro; dias sem corrida: 0 na janela, 0 no treino desde 2024-04-01; NaN das colunas nas linhas pontuadas: {"nce_mean": 0.0, "nce_sd": 0.0, "nce_grad": 0.0} %.
- Malhadinha: 15438 horas pontuadas em 647 dias, as mesmas em todos os braços; P contra os caches de produção → reproduz ({"lgbm": {"rows": 17646, "missing": 0, "max_abs": 0.0}, "seed": {"rows": 17646, "missing": 0, "max_abs": 0.0}}); os 12 pontos baixados são os do registro; dias sem corrida: 0 na janela, 0 no treino desde 2024-04-01; NaN das colunas nas linhas pontuadas: {"nce_mean": 0.0, "nce_sd": 0.0, "nce_grad": 0.0} %.

**Cacimbas** (saída entregue; CRPS completo e RMSE da mediana da grade em MW)

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|
| P | 9.693 | 17.603 | 0.523 | 0.799 | 43.3 | 0.0292 |
| R | 9.690 | 17.596 | 0.523 | 0.799 | 43.2 | 0.0294 |
| Rp | 9.694 | 17.602 | 0.524 | 0.799 | 43.3 | 0.0292 |
| E | 9.671 | 17.564 | 0.522 | 0.800 | 43.1 | 0.0306 |
| P_L | 9.928 | 18.007 | 0.512 | 0.800 | 43.8 | 0.0253 |
| R_L | 9.908 | 17.979 | 0.512 | 0.802 | 43.9 | 0.0286 |
| Rp_L | 9.922 | 18.000 | 0.515 | 0.800 | 44.0 | 0.0266 |
| E_L | 9.803 | 17.818 | 0.508 | 0.799 | 43.4 | 0.0250 |

| comparação | CRPS | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2026 |
|---|---|---|---|---|---|
| R vs P | +0.04 % [-0.04; +0.10] | -0.02 % [-0.09; +0.05] | +0.13 % [+0.02; +0.26] | +0.04 % [-0.03; +0.10] | +0.13 % [+0.03; +0.24] |
| R vs Rp | +0.04 % [-0.03; +0.11] | -0.01 % [-0.11; +0.10] | +0.12 % [+0.03; +0.20] | +0.03 % [-0.03; +0.10] | +0.09 % [+0.02; +0.17] |
| Rp vs P | -0.01 % [-0.06; +0.06] | -0.02 % [-0.09; +0.06] | +0.01 % [-0.08; +0.11] | +0.00 % [-0.05; +0.06] | +0.04 % [-0.04; +0.13] |
| R vs E | -0.20 % [-0.35; -0.03] | -0.27 % [-0.46; -0.05] | -0.08 % [-0.35; +0.15] | -0.18 % [-0.32; -0.04] | -0.14 % [-0.36; +0.06] |
| E vs P | +0.23 % [+0.07; +0.37] | +0.25 % [+0.04; +0.44] | +0.21 % [+0.01; +0.43] | +0.22 % [+0.09; +0.35] | +0.27 % [+0.08; +0.47] |
| R_L vs P_L | +0.20 % [-0.10; +0.50] | +0.02 % [-0.30; +0.32] | +0.48 % [+0.01; +1.02] | +0.16 % [-0.14; +0.45] | +0.47 % [+0.02; +1.00] |
| R_L vs Rp_L | +0.14 % [-0.19; +0.42] | -0.03 % [-0.51; +0.39] | +0.39 % [+0.04; +0.82] | +0.12 % [-0.19; +0.40] | +0.35 % [+0.03; +0.72] |
| R_L vs E_L | -1.06 % [-1.77; -0.34] | -1.22 % [-2.17; -0.24] | -0.83 % [-2.10; +0.23] | -0.90 % [-1.55; -0.24] | -0.78 % [-1.90; +0.15] |

Importância (ganho) no último ajuste de R (33 colunas): `nce_mean` 2.9 % (posição 8), `nce_sd` 2.6 % (posição 11), `nce_grad` 0.6 % (posição 23).

Métricas padrão, Cacimbas (q50 = mediana da grade entregue; capacidade 86.1 MW; IC de bloco de 7 dias):

*todas as horas*

15390 horas em 645 dias.

| método | NMAE % cap. | NRMSE % cap. |
|---|---|---|
| P | 15.98 [15.45; 16.56] | 20.44 [19.82; 21.16] |
| R | 15.97 [15.44; 16.55] | 20.43 [19.81; 21.16] |
| Rp | 15.98 [15.46; 16.56] | 20.44 [19.82; 21.16] |
| prev | 17.33 [16.62; 18.15] | 22.88 [21.90; 23.94] |
| prog | 16.44 [15.81; 17.16] | 21.76 [20.98; 22.66] |
| R − P (pp) | -0.01 [-0.02; -0.00] | -0.01 [-0.02; +0.00] |
| R − prev (pp) | -1.36 [-1.82; -0.91] | -2.45 [-3.09; -1.85] |
| R − prog (pp) | -0.47 [-0.84; -0.07] | -1.33 [-1.82; -0.82] |
| P − prog (pp) | -0.46 [-0.83; -0.06] | -1.33 [-1.83; -0.81] |

*com corte*

5275 horas em 552 dias.

| método | NMAE % cap. | NRMSE % cap. |
|---|---|---|
| P | 15.92 [14.91; 17.06] | 20.98 [19.69; 22.33] |
| R | 15.91 [14.91; 17.06] | 20.98 [19.68; 22.34] |
| Rp | 15.92 [14.92; 17.06] | 20.98 [19.69; 22.32] |
| prev | 19.46 [18.02; 21.13] | 26.50 [24.62; 28.53] |
| prog | 16.48 [15.18; 18.03] | 23.06 [21.46; 24.97] |
| R − P (pp) | -0.00 [-0.02; +0.01] | +0.00 [-0.02; +0.02] |
| R − prev (pp) | -3.54 [-4.51; -2.54] | -5.52 [-6.71; -4.29] |
| R − prog (pp) | -0.56 [-1.54; +0.29] | -2.07 [-3.25; -1.06] |
| P − prog (pp) | -0.56 [-1.53; +0.28] | -2.08 [-3.26; -1.07] |

*sem corte*

10115 horas em 641 dias.

| método | NMAE % cap. | NRMSE % cap. |
|---|---|---|
| P | 16.01 [15.54; 16.58] | 20.15 [19.56; 20.82] |
| R | 15.99 [15.53; 16.56] | 20.13 [19.55; 20.81] |
| Rp | 16.01 [15.54; 16.57] | 20.15 [19.56; 20.82] |
| prev | 16.22 [15.65; 16.80] | 20.74 [20.07; 21.44] |
| prog | 16.41 [15.84; 17.02] | 21.06 [20.37; 21.77] |
| R − P (pp) | -0.02 [-0.03; -0.00] | -0.02 [-0.03; -0.00] |
| R − prev (pp) | -0.22 [-0.58; +0.16] | -0.61 [-1.09; -0.13] |
| R − prog (pp) | -0.42 [-0.77; -0.03] | -0.92 [-1.40; -0.44] |
| P − prog (pp) | -0.40 [-0.75; -0.01] | -0.91 [-1.39; -0.43] |

**Malhadinha** (saída entregue; CRPS completo e RMSE da mediana da grade em MW)

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|
| P | 2.663 | 4.858 | 0.534 | 0.807 | 11.6 | 0.0603 |
| R | 2.661 | 4.855 | 0.533 | 0.807 | 11.5 | 0.0611 |
| Rp | 2.662 | 4.854 | 0.533 | 0.807 | 11.6 | 0.0604 |
| E | 2.657 | 4.849 | 0.532 | 0.807 | 11.5 | 0.0595 |
| P_L | 2.744 | 5.014 | 0.522 | 0.804 | 11.9 | 0.0511 |
| R_L | 2.730 | 4.994 | 0.519 | 0.805 | 11.8 | 0.0501 |
| Rp_L | 2.734 | 4.991 | 0.520 | 0.805 | 11.9 | 0.0505 |
| E_L | 2.712 | 4.963 | 0.515 | 0.805 | 11.7 | 0.0520 |

| comparação | CRPS | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2026 |
|---|---|---|---|---|---|
| R vs P | +0.07 % [-0.01; +0.18] | -0.00 % [-0.12; +0.11] | +0.19 % [+0.04; +0.39] | +0.06 % [-0.01; +0.14] | +0.12 % [-0.01; +0.28] |
| R vs Rp | +0.02 % [-0.09; +0.13] | -0.11 % [-0.25; +0.02] | +0.21 % [+0.04; +0.41] | -0.02 % [-0.13; +0.07] | +0.14 % [+0.00; +0.31] |
| Rp vs P | +0.06 % [-0.00; +0.13] | +0.11 % [+0.02; +0.21] | -0.02 % [-0.10; +0.05] | +0.09 % [+0.01; +0.18] | -0.02 % [-0.10; +0.04] |
| R vs E | -0.17 % [-0.30; -0.05] | -0.19 % [-0.37; -0.01] | -0.14 % [-0.34; +0.03] | -0.14 % [-0.26; -0.02] | -0.15 % [-0.36; +0.03] |
| E vs P | +0.25 % [+0.11; +0.39] | +0.19 % [+0.06; +0.32] | +0.34 % [+0.08; +0.63] | +0.20 % [+0.09; +0.32] | +0.27 % [+0.04; +0.53] |
| R_L vs P_L | +0.53 % [+0.10; +1.07] | +0.20 % [-0.28; +0.72] | +1.02 % [+0.19; +2.13] | +0.40 % [+0.00; +0.86] | +0.69 % [-0.09; +1.68] |
| R_L vs Rp_L | +0.14 % [-0.41; +0.73] | -0.48 % [-1.12; +0.12] | +1.04 % [+0.14; +2.12] | -0.05 % [-0.59; +0.50] | +0.71 % [-0.10; +1.74] |
| R_L vs E_L | -0.67 % [-1.24; -0.11] | -0.59 % [-1.36; +0.18] | -0.80 % [-1.76; -0.00] | -0.62 % [-1.19; -0.08] | -0.93 % [-1.83; -0.16] |

Importância (ganho) no último ajuste de R (33 colunas): `nce_mean` 0.6 % (posição 25), `nce_sd` 1.6 % (posição 12), `nce_grad` 0.6 % (posição 26).

Métricas padrão, Malhadinha (q50 = mediana da grade entregue; capacidade 23.1 MW; IC de bloco de 7 dias):

*todas as horas*

15390 horas em 645 dias.

| método | NMAE % cap. | NRMSE % cap. |
|---|---|---|
| P | 16.35 [15.64; 17.23] | 21.02 [20.21; 22.03] |
| R | 16.33 [15.63; 17.20] | 21.01 [20.19; 22.01] |
| Rp | 16.34 [15.63; 17.21] | 21.00 [20.20; 22.00] |
| prev | 19.47 [18.73; 20.47] | 24.98 [24.05; 26.19] |
| prog | 18.60 [17.84; 19.60] | 24.21 [23.27; 25.42] |
| R − P (pp) | -0.02 [-0.04; -0.00] | -0.01 [-0.03; +0.00] |
| R − prev (pp) | -3.14 [-3.82; -2.48] | -3.97 [-4.70; -3.29] |
| R − prog (pp) | -2.27 [-2.93; -1.63] | -3.20 [-3.94; -2.51] |
| P − prog (pp) | -2.25 [-2.92; -1.61] | -3.18 [-3.93; -2.50] |

*com corte*

4949 horas em 539 dias.

| método | NMAE % cap. | NRMSE % cap. |
|---|---|---|
| P | 15.57 [14.22; 17.05] | 20.86 [19.22; 22.61] |
| R | 15.55 [14.20; 17.02] | 20.84 [19.21; 22.58] |
| Rp | 15.55 [14.22; 17.01] | 20.82 [19.20; 22.56] |
| prev | 18.22 [16.43; 20.45] | 24.71 [22.46; 27.26] |
| prog | 14.97 [13.30; 17.03] | 21.37 [19.06; 24.07] |
| R − P (pp) | -0.03 [-0.05; -0.01] | -0.02 [-0.04; +0.00] |
| R − prev (pp) | -2.67 [-3.98; -1.51] | -3.87 [-5.33; -2.39] |
| R − prog (pp) | +0.57 [-0.40; +1.53] | -0.53 [-1.89; +0.80] |
| P − prog (pp) | +0.60 [-0.38; +1.57] | -0.51 [-1.87; +0.84] |

*sem corte*

10441 horas em 641 dias.

| método | NMAE % cap. | NRMSE % cap. |
|---|---|---|
| P | 16.71 [15.97; 17.60] | 21.10 [20.23; 22.10] |
| R | 16.70 [15.97; 17.59] | 21.09 [20.21; 22.08] |
| Rp | 16.71 [15.98; 17.59] | 21.09 [20.22; 22.08] |
| prev | 20.07 [19.23; 21.22] | 25.10 [24.06; 26.44] |
| prog | 20.31 [19.49; 21.47] | 25.44 [24.41; 26.74] |
| R − P (pp) | -0.01 [-0.03; +0.00] | -0.01 [-0.03; +0.01] |
| R − prev (pp) | -3.37 [-4.38; -2.51] | -4.02 [-5.09; -3.06] |
| R − prog (pp) | -3.61 [-4.61; -2.77] | -4.35 [-5.44; -3.37] |
| P − prog (pp) | -3.60 [-4.60; -2.76] | -4.34 [-5.43; -3.37] |

### Portão G116

| item | vale? |
|---|---|
| 1 CRPS de R contra P com IC > 0 (Cacimbas) | **não vale** |
| 2 R contra Rp com IC > 0 | **não vale** |
| 3 item 6: R contra P em 2026 ≥ 0 | vale |
| 4 RMSE da mediana de R contra P ≥ 0 | vale |
| 5 cobertura de R 0,80 ± 0,03 | vale |
| 6 controle Malhadinha (R contra P: limite inferior ≥ −0,5 %, CRPS e RMSE) | vale |
| 7 igualdade e insumo (P = caches de produção, os 12 pontos do registro, NaN ≤ 3 %) | vale |

**Resultado de G116:** **não vale**: a variante fica **descritiva**, nada é emitido nem declarado.

<!-- G116 {"family": false, "holds": false, "items": {"1_crps": false, "2_placebo": false, "3_2026": true, "4_rmse": true, "5_cover": true, "6_control": true, "7_equality": true}} -->

### Família de Holm (relato)

Recorte 2026, Cacimbas, R contra P: CRPS +0.13 % [+0.02; +0.26], RMSE +0.13 % [+0.03; +0.24] → não entra na família.

### Leitura (escrita depois dos números, não decide nada)

- **O portão G116 não vale** (itens 1 e 2). Na Cacimbas, R contra P fica em +0,04 % [−0,04; +0,10] no CRPS completo entregue e R contra o placebo Rp em +0,04 % [−0,03; +0,11]; os itens 3 a 7 valem (2026 +0,13 % [+0,02; +0,26], RMSE +0,04 %, cobertura 0,799, Malhadinha +0,07 % [−0,01; +0,18] no CRPS e +0,06 % [−0,01; +0,14] no RMSE, P igual aos caches). A variante fica **descritiva**.
- **O índice regional rende menos que o ponto único.** O braço descritivo E (as 4 colunas da H86 no ponto da usina, com o mesmo início de treino) vence R nas duas usinas: R contra E −0,20 % [−0,35; −0,03] na Cacimbas e −0,17 % [−0,30; −0,05] na Malhadinha; no LightGBM sozinho, R_L contra E_L −1,06 % [−1,77; −0,34]. Média, desvio e gradiente da média dos membros em 12 pontos perdem a informação que o ponto da usina carrega (a dispersão e os quantis do ensemble no próprio ponto); a coerência espacial que a H99 sugeria faltar não aparece como ganho por este caminho.
- **Diluição:** R_L contra P_L +0,20 % [−0,10; +0,50] na Cacimbas (2026 +0,48 % [+0,01; +1,02]); a saída entregue fica com ~0,2 disso (+0,04 %), como declarado no registro. Na Malhadinha o LightGBM sozinho ganha mais (+0,53 % [+0,10; +1,07]), mas não contra o placebo (+0,14 % [−0,41; +0,73]).
- **E contra P (descritivo, fora do portão):** +0,23 % [+0,07; +0,37] na Cacimbas e +0,25 % [+0,11; +0,39] na Malhadinha, com 2025 e 2026 positivos nas duas; é a H86 com o início de treino da produção (2024-03-01, março de 2024 NaN) em vez de 2024-04-01 (lá: +0,18 % [+0,03; +0,33] contra P). Visto depois dos números, não conta como evidência; seria outro registro.
- **Métricas padrão:** a mudança é invisível no NMAE (Cacimbas R − P −0,01 pp); a produção já vence o ONS `prog` na Cacimbas (P − prog −0,46 pp [−0,83; −0,06]) e R não muda isso.
- **Verificações:** P reproduz os caches de produção nas duas usinas (|Δ| = 0) e o CRPS e o RMSE de P da Cacimbas (9,693 e 17,603 MW) são os da H110 e da H114, estudos independentes; 925 corridas, 0 dias sem corrida, 0 % de NaN nas linhas pontuadas. Uma só execução (não houve 2ª execução para conferir o determinismo byte a byte).
- **Destino:** descritiva. Nada é declarado nem emitido.
