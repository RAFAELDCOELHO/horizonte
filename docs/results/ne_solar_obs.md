# Irradiância medida nas usinas de D−1 na solar do NE (H104)

## Pré-registro

Escrito em 2026-10-24 **antes** de qualquer código de estudo e de qualquer número desta hipótese. Antes do congelamento só se fez: leitura de código e de documentos (`scripts/archive_ons_detail.py`; `scripts/experiments/plants_obs_wind.py` e `plants_obs_wind.md`, H75; `ne_solar_kt.py` e `ne_solar_kt.md`, H95; `recency_weights.py`, `pit_recal.py`, `sol_twostage.py`, `ne_bottom_up.py`, `ne_net_load.md`, `standard_metrics.py`; `src/data/operational.py`) e quatro sondas de **disponibilidade**, nenhuma ligada ao alvo nem a um valor de irradiância:

- **O dicionário do ONS** do conjunto `restricao_coff_fotovoltaica_detail` (`DicionarioDados_RestricaoContrainedoff_UsiFotovoltaica_Detail.json`, sha256 `ebad61e588c5…de57f5e`, baixado do bucket do ONS em 2026-10-24): `val_irradianciaverificado` é a "irradiância verificada, em W/m2" (o dicionário não diz se é horizontal ou no plano dos módulos); `flg_dadoirradianciainvalido` e `flg_dadoirradianciasupervisaoinvalido` = 1 quando a medida falhou por mais de 6 minutos na meia hora; `nom_origemirradiancia` é "Supervisão" ou o dado "fornecido pelo Agente em Pós-Operação"; `val_geracaoestimada` sai da irradiância verificada e da curva irradiância × potência. A página do conjunto avisa que os dados "podem ser atualizados após a sua publicação".
- **O histórico**: o catálogo do ONS lista os arquivos mensais `.parquet` de **2024-04** a 2026-10 (32 meses), não desde 2021-10 como o pedido supunha (isso vale para a eólica).
- **O arquivo diário** `data/ons_detail/fotovoltaica/` (`scripts/archive_ons_detail.py`, só as linhas do NE de D−1): 4 primeiras cópias (D−1 = 2026-10-20..23), `Last-Modified` do S3 entre 12:06:36 e 12:07:13 BRT de D e coletadas entre 13:25 e 14:44 BRT; 309 usinas e 14 832 linhas por dia (48 meias horas, rótulo do **início** da meia hora, BRT); e 2 versões `.v19` (D−1 = 10-21 e 10-22, regravadas às ~19:07 BRT de D com o dia D−1 mudado) mais um marcador `.v19.json` (10-20, arquivo regravado e o dia igual). No dia 10-21: todas as linhas com origem "Supervisão", 994 de 14 832 com as duas flags = 1, nenhuma irradiância ausente.
- **O SIGA** local (`data/raw/aneel_siga/siga-empreendimentos-geracao.csv`, 2026-10-01): traz `IdeNucleoCEG`, `CodCEG` e `MdaPotenciaFiscalizadaKw` por usina; o `ceg` do ONS (`UFV.RS.BA.049939-0.01`) e o `CodCEG` do SIGA (`UFV.RS.BA.049939-0.1`) têm o mesmo núcleo de 6 dígitos.

Nenhum modelo com as colunas abaixo foi ajustado e nenhum número de nenhum braço existe; nenhuma média de irradiância, erro de NWP, correlação ou acurácia foi calculada. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo, com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** com a linha do ledger (item 7), antes do código. Regra do sha256 do texto: da linha `## Pré-registro` até a linha anterior à primeira linha que começa por `## Resultado` ou por `## Desvio do pré-registro` (ou o fim do arquivo), sem as quebras de linha finais (`algo_gate.prereg_sha`).

O estudo tem uma só parte, **H104a**, retrospectiva e de desenvolvimento, que decide só se a variante vira **candidata a sombra**. Este estudo não declara nada.

### Origem da hipótese

- **A distância que sobra** (`standard_metrics.md`, H89; `external_benchmark.md`, H92): nas horas de sol sem corte, a solar do NE erra NMAE 4,45 % da capacidade contra 3,95 % do ONS, e o WAPE é cerca do dobro do europeu. Nada do que foi testado na solar fechou isso: H53/H54 (pontos regionais, precipitação e orvalho), H78 (potencial × retenção), H87 (radiação do IFS ENS), H95 (índice de céu claro como alvo) e H91 (média por NWP, +1,30 %, que a H94 mostrou ser efeito de conjunto).
- **A fonte nova**: a irradiância medida no SCADA de cada usina fotovoltaica do NE, publicada pelo ONS por meia hora com D−1 até 23:30 por volta das 12:07 BRT de D, antes da emissão das 13:00. Hoje a solar vê o céu só pelo NWP (GFS, IFS e ICON em três sítios) e pela própria geração de D−1.

### Por que a H75 falhou, e o que é diferente aqui

A H75 (`plants_obs_wind.md`) pôs o vento medido de D−1 (média de 6 h e de 24 h, erro do NWP a 100 m, razão estimada/verificada) nas duas usinas eólicas e perdeu: −0,05 % de RMSE e −0,08 % de CRPS na Cacimbas, as colunas de vento com 0,0 a 0,1 % da importância, e o placebo igual. A leitura: a geração realizada de D−1, que a produção já tem (`last_obs`, `mean_24h`, `same_hour_d1`), carrega o mesmo nível de vento; o vento 25 a 48 h depois da última medida já perdeu quase toda a persistência; e o anemômetro de uma usina é uma medida ruidosa e local. O que muda aqui, e que pode não bastar:

1. **Agregado em vez de usina.** A média ponderada pela capacidade de cerca de 300 usinas tem a mesma área do alvo (o NE solar) e dilui o ruído de cada sensor; a da H75 era um ponto.
2. **Irradiância em vez de vento, e sem o corte.** A geração é quase linear na irradiância (no vento é cúbica e satura). O `kt_d1` de produção é o índice de céu claro da **geração** de D−1, que vem cortada pelo ONS (o corte da solar do NE é grande desde 2025, H78) e escalada pela capacidade que cresce; a irradiância medida dá o estado do céu de D−1 sem o corte e sem a escala.
3. **Nuvem com persistência sinótica.** Os regimes de nuvem do NE (ZCIT, VCAN, ondas de leste, frentes no sul da BA) duram de um a três dias, e o erro do GHI dos NWPs nesses regimes tende a persistir; a medida de D−1 contra o NWP que a produção tinha para D−1 dá o viés do dia de cada modelo.

O risco que a H75 já mostrou fica: a persistência pode já estar no `kt_d1`, e o prazo é o mesmo (25 a 48 h depois da última meia hora).

### Hipótese

**H104:** somar à receita de produção da solar do NE cinco colunas fixas da irradiância medida nas usinas em D−1 e do erro do GHI de cada NWP em D−1 contra ela (S contra P) reduz o CRPS completo da D+1, e o ganho vem da medida do próprio dia (placebo Sp).

### Série

`ne_sol`, alvo D+1 00 a 23 h, emissão em D 13:00 BRT, tudo em UTC−3 (Fortaleza).

### Dados

- **Irradiância medida:** os arquivos mensais `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_AAAA_MM.parquet` do bucket do ONS (o URL de `archive_ons_detail.url_for`), 2024-04..2026-10, baixados por `scripts/experiments/ne_solar_obs.py --stage fetch` (um GET por mês ausente) para `data/raw/ons_detail_sol/` do checkout principal (fora do git), com sha256, tamanho, `Last-Modified` e hora de cada download num manifesto; o sha256 de cada arquivo vai para a seção "Resultado". O esquema tem de ser o de `archive_ons_detail.SCHEMAS["fotovoltaica"]`, senão o estudo para. Só as linhas com `id_subsistema == "NE"`. É o histórico **consolidado** (ver o risco de revisão abaixo).
- **Sem rede no estudo:** `NEML_NWP_OFFLINE=1` (caches de NWP como estão) e `standard_metrics._forbid_network` nos estágios `parity` e `describe`. O estágio `fetch` só resolve `ons-aws-prod-opendata.s3.amazonaws.com` e `dados.ons.org.br` (`ne_bottom_up.allow_only`); o Open-Meteo e qualquer outro host são recusados.
- **Pesos:** a potência fiscalizada do SIGA local (`MdaPotenciaFiscalizadaKw` / 1000, MW), casada pelo núcleo de 6 dígitos do CEG (`IdeNucleoCEG` do SIGA, só `SigTipoGeracao == "UFV"`; no ONS, os 6 dígitos entre o terceiro ponto e o hífen de `ceg`). Havendo mais de uma linha do SIGA com o mesmo núcleo, vale a de maior `DatInicioVigencia`. Uma usina do ONS sem casamento fica fora das médias (o número e a fração das linhas sem casamento vão para o resultado). O peso é fixo (o SIGA de 2026-10-01); cada meia hora pondera só as usinas que têm linha nela.
- **Quadro e treino:** o quadro de produção da solar (`recency_weights.ne_world("sol")`, GFS + IFS + ICON, 60 features), `operational_d1.walk_forward` com refit mensal (treino: `issue_date` ≥ `NWP_TRAIN_START` = 2024-03-01 e `target_time` ≤ `obs_cutoff(m)`), `D1QuantileModel` com `_PARAMS` sem ajuste, a entrega de `recency_weights.deliver_ne` (calibrador de produção sobre os resíduos do próprio braço, grade de 99 níveis, recorte em [0, capacidade SIGA do dia de emissão]). As linhas de treino de emissões antes de 2024-04-02 ficam com as colunas NaN (o histórico começa em 2024-04; o LightGBM trata NaN como ausente); o número vai para o resultado.

### Pré-tratamento (fixo)

Por usina e meia hora: descartam-se as linhas com `flg_dadoirradianciainvalido` = 1 **ou** `flg_dadoirradianciasupervisaoinvalido` = 1, e as com `val_irradianciaverificado` ausente, negativo ou acima de 1 500 W/m². Linhas repetidas de (`id_ons`, `din_instante`) ficam com a última. Nada é imputado.

1. **Meia hora do NE:** média ponderada pelos pesos das usinas válidas; vale se o peso das válidas for ≥ 50 % do peso das usinas casadas com linha naquela meia hora, senão NaN.
2. **Hora:** a hora h (início da hora, a convenção do alvo) é a média das meias horas válidas com `din_instante` h:00 e h:30; nenhuma válida, NaN.
3. **Horas de sol de D−1:** as horas h de D−1 com `clearsky_ghi` ≥ 50 W/m² (a função de produção `data.operational.clearsky_ghi`, Haurwitz, média dos sítios `TECH_SITES["sol"]` no meio da hora; o g0 da H95). O dia D−1 é válido se tiver valor medido em pelo menos metade das horas de sol; senão as cinco colunas da emissão de D ficam NaN.

### As cinco colunas (fixas, nesta ordem; as mesmas nas 24 horas-alvo de D+1)

Na emissão de D, só as meias horas de D−1 00:00..23:30 (nada de D, nem o que o arquivo por acaso tiver de D) e só o quadro de produção da emissão de D−2 (a previsão D+1 que a produção tinha para D−1, com o mesmo prazo da de hoje):

1. `obs_irr_d1`: média da irradiância horária medida nas horas de sol de D−1 com valor (W/m²).
2. `obs_kt_d1`: índice de claridade medido de D−1, Σ irradiância / Σ `clearsky_ghi` sobre as mesmas horas.
3. `obs_err_gfs_d1`, 4. `obs_err_ifs_d1`, 5. `obs_err_icon_d1`: para cada modelo, a média sobre as horas de sol de D−1 com valor medido e NWP de (GHI do NWP − irradiância medida), em W/m², com o GHI do NWP da hora h = a média dos três sítios de `nwp[_ifs|_icon]_shortwave_radiation_next_<sítio>` (a média da hora [h, h+1), a mesma hora da medida) na linha do quadro de produção da emissão de D−2 com alvo na hora h de D−1. Sem essa linha em nenhuma hora de sol, a coluna fica NaN.

Parâmetros livres escolhidos com dados neste estudo: **0** (os limiares de 1 500 W/m², 50 %, 50 W/m² e as janelas estão fixados aqui).

### Corte point-in-time e o risco de revisão

O arquivo de D−1 sai às ~12:07 BRT de D, antes das 13:00; a emissão de D só usa o que existe até 13:00 de D, isto é, as meias horas até D−1 23:30. O estudo lê o histórico consolidado, que o ONS revisa na pós-operação (origem "Agente", regravação das ~19:00 e dos meses anteriores): o histórico pode ser mais limpo que a cópia das 12:07. O risco é declarado e medido, sem entrar no portão:

`--stage parity` grava, antes de `--stage describe` e num commit próprio, uma subseção da seção "Resultado" com:

1. **Cópia das 12:07 contra o histórico consolidado**, nos dias em que as duas existem (as primeiras cópias de `data/ons_detail/fotovoltaica/` contra o mês 2026-10 baixado pelo `fetch`; e as `.v19`): por dia, as linhas de usina e meia hora com irradiância ou flag diferentes (número e fração), o |Δ| máximo da irradiância, e as cinco colunas da emissão de D calculadas com cada cópia (|Δ|; os erros do NWP com o quadro de produção, se a emissão de D−2 estiver nele, senão só as duas primeiras).
2. **Revisão no histórico:** a fração das linhas de usina e meia hora com `nom_origemirradiancia` diferente de "Supervisão", por mês, na janela de 2025-01 a 2026-10.
3. **Hora de publicação:** o `Last-Modified` das cópias arquivadas (horas de D) e de cada arquivo mensal no `fetch` (só a última gravação; não dá a hora da primeira publicação).

Leitura, declarada antes: a paridade **não** entra no portão; ela qualifica o resultado. Com só 4 dias de cópia das 12:07, qualquer ganho de S depende de a cópia das 12:07 ser, nas cinco colunas, a do histórico.

### Braços

- **P** = produção recalculada, que tem de reproduzir o cache `operational_d1_preds_sol_b_mnwp.parquet` **bit a bit** (q0.1, q0.5, q0.9 crus; |Δ| máx. 0, nenhuma linha faltante), senão o estudo para.
- **S** = P + as cinco colunas (o braço da H104).
- **Sp** (placebo, regra da H90) = S com as cinco colunas de um dia de emissão doador do mesmo mês-calendário (`sol_twostage.placebo_days`, semente 0, as cinco colunas e as 24 horas de um dia juntas), no treino e na previsão.

### H104a: retrospectiva (desenvolvimento, sem veredito)

#### Janela, linhas e métricas

Dias de emissão **2025-01-01..2026-10-12**. Linhas pontuadas: as que todos os braços entregam com realizado, intervalo e grade densa finitos, e `clearsky_ghi` > 0 (`pit_recal.scored_rows`).

- **Primária (m = 1):** ganho de CRPS completo de S contra P, IC de bloco móvel de 7 dias (`algo_gate.block_skill_ci`, 1000 sorteios, semente 0), 95 %.
- **Secundárias:** S contra Sp (IC 95 %); RMSE do q50 de S contra P (`models.d1.block_bootstrap_skill`); os ganhos em 2025 e em 2026; cobertura do intervalo entregue de 80 %; P(y ≤ q50); desvio máximo do PIT de 10 classes.
- **Descritivas (não decidem):** Sp contra P; S contra P por tercil de `obs_kt_d1` (tercis sobre os dias pontuados com valor; sem valor num grupo à parte); a importância (ganho) das cinco colunas no último ajuste de S; a fração NaN das colunas na janela e no treino.
- **Métricas padrão contra o ONS (descritivas, a pergunta que motiva):** NMAE e NRMSE do q50 de P, S e Sp e do `val_previsao` e `val_programado` do ONS em % da capacidade SIGA da data-alvo, só nas horas de sol pontuadas, em todas, com corte e sem corte (corte do NE > 1 % da capacidade), com IC 95 % das diferenças S − P, S − ONS `prog` e P − ONS `prog`, pelas funções de `standard_metrics.py` (`ne_ons`, `siga_capacity`, `cut_state`, `score`). O `val_programado` sai depois da emissão das 13:00, com informação que a emissão não tem.

#### Portão G104 (célula única; vira candidata a sombra?)

Calculado por `scripts/experiments/ne_solar_obs.py --stage describe`, a criar depois do commit deste registro. Vale se, ao mesmo tempo:

1. S contra P: ganho de CRPS completo com limite inferior do IC 95 % > 0;
2. S contra Sp: limite inferior do IC 95 % > 0;
3. item 6: ganho pontual de S contra P ≥ 0 em 2026-01-01..2026-10-12;
4. ganho pontual do RMSE do q50 de S contra P ≥ 0;
5. cobertura entregue de S em 0,80 ± 0,02 e PIT de S ≤ PIT de P + 0,01;
6. igualdade: P reproduz o cache de produção bit a bit.

Leitura: vale → candidata `ne_solar_obs` (S); não vale → descritiva. Nada é declarado por este estudo; o resultado é gravado na seção "Resultado" por commit, antes de qualquer declaração. Nenhuma sombra antes de a cópia das 12:07 ter ≥ 30 dias de paridade com o histórico e de o arquivo diário rodar antes das 13:00 (hoje coleta às 13:25).

### Vazamento: testes exigidos antes de qualquer número

Todos vistos primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_ne_solar_obs.py`:

1. **Envenenamento do futuro, tolerância zero.** Corromper as meias horas com `din_instante` ≥ D 00:00 e o NWP do quadro das emissões ≥ D−1 deixa as cinco colunas de toda emissão ≤ D idênticas; corromper a meia hora de D−1 23:30 as muda. Num walk-forward sintético de S, corromper o realizado depois do corte do mês m, as features das emissões posteriores ao mês m e as meias horas a partir do último dia de emissão do mês deixa os quantis do mês m idênticos.
2. **Controle vermelho permanente.** Uma versão que lê as meias horas de D como se fossem de D−1 é apanhada pelo teste 1.
3. **Valores à mão.** Flags, faixa, média ponderada, regra dos 50 % do peso, hora, horas de sol, `obs_kt_d1` e os erros por modelo batem com valores calculados à mão; o casamento dos CEGs do ONS e do SIGA bate em casos à mão.
4. **Placebo.** Sp move só as cinco colunas, dias inteiros dentro do mês-calendário; o resto do quadro fica idêntico.
5. **A produção fica intacta:** P é `operational_d1.walk_forward` bit a bit; rodar o estudo não altera o quadro.
6. **Rede.** `parity` e `describe` recusam qualquer conexão; `fetch` recusa qualquer host fora dos dois do ONS.

### Família de Holm da promoção (política do ledger, item 6)

A incumbente equivalente é a produção da solar do NE (P). S só entraria na família de promoção se o portão valesse **e** S vencesse P no recorte 2026-01-01..2026-10-12 com IC 95 % > 0 em CRPS completo **e** em RMSE do q50. Relatado, não declarado.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12, inclusive o G104; os descritivos (Sp contra P, os tercis, a importância, as métricas contra o ONS); qualquer variante derivada depois de ver o resultado (outras colunas, janelas da tarde, a irradiância de D até 12:00, só as linhas de "Supervisão", outro peso, por estado, `val_geracaoestimada`, a eólica, as usinas): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda `src/`, `config/`, workflows, o arquivo diário, a emissão ou o site. Não declara sombra. Não acessa a rede fora do estágio `fetch` e dos dois hosts do ONS. Não reajusta nada depois de ver resultado.

### Como rodar (a criar depois do commit deste registro)

```
PYTHONPATH=src:scripts:scripts/experiments nice -n 15 .venv/bin/python scripts/experiments/ne_solar_obs.py --stage fetch
NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 .venv/bin/python scripts/experiments/ne_solar_obs.py --stage parity
NEML_NWP_OFFLINE=1 OMP_NUM_THREADS=3 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 .venv/bin/python scripts/experiments/ne_solar_obs.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/ne_solar_obs.py --stage describe` em 2026-10-24. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se S vira candidata a sombra (portão G104), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do pré-registro (`tests/experiments/test_ne_solar_obs.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número; a paridade abaixo foi gravada por commit antes do portão. Caches de NWP lidos como estão (`NEML_NWP_OFFLINE=1`) e toda conexão de rede recusada.

### Paridade e hora de publicação (medidas antes de qualquer número do portão)

Gerado por `--stage parity` (sem rede) a partir do que `--stage fetch` baixou (só hosts do ONS).

**1. Cópia das 12:07 (e a das 19h) contra o histórico consolidado.** Cada cópia de `data/ons_detail/fotovoltaica/` (dia D−1, só o NE) contra as linhas do mesmo dia no mês 2026-10 baixado pelo `fetch`; linhas = usina × meia hora; as colunas da emissão D calculadas com cada lado (os erros do NWP ficam fora: as emissões D−2 dessas datas não estão no quadro de produção).

| arquivo | versão | Last-Modified (BRT) | linhas cópia / consolidado / em ambos | irradiância diferente | flag diferente | \|Δ\| máx. (W/m²) | `obs_irr_d1` cópia / consolidado | `obs_kt_d1` cópia / consolidado |
|---|---|---|---|---|---|---|---|---|
| `2026-10-20.parquet` | first | 2026-10-21 12:07:13 | 14832 / 14832 / 14832 | 1335 (9.00 %) | 118 | 1142.67 | 708.20 / 711.27 | 1.0005 / 1.0048 |
| `2026-10-21.parquet` | first | 2026-10-22 12:06:55 | 14832 / 14832 / 14832 | 508 (3.43 %) | 56 | 1201.04 | 775.00 / 775.58 | 1.0942 / 1.0950 |
| `2026-10-21.v19.parquet` | v19 | 2026-10-22 19:06:59 | 14832 / 14832 / 14832 | 177 (1.19 %) | 9 | 419.20 | 775.25 / 775.58 | 1.0946 / 1.0950 |
| `2026-10-22.parquet` | first | 2026-10-23 12:07:04 | 14832 / 14832 / 14832 | 69 (0.47 %) | 1 | 139.21 | 730.71 / 730.87 | 1.0311 / 1.0313 |
| `2026-10-22.v19.parquet` | v19 | 2026-10-23 19:07:56 | 14832 / 14832 / 14832 | 0 (0.00 %) | 0 | 0.00 | 730.87 / 730.87 | 1.0313 / 1.0313 |
| `2026-10-23.parquet` | first | 2026-10-24 12:06:36 | 14832 / 14832 / 14832 | 0 (0.00 %) | 0 | 0.00 | 758.42 / 758.42 | 1.0697 / 1.0697 |

**2. Revisão no histórico.** Linhas do NE (usina × meia hora) com `nom_origemirradiancia` diferente de "Supervisão" (dado do agente na pós-operação), por mês:

| mês | linhas | não Supervisão | fração |
|---|---|---|---|
| 2025-01 | 354 432 | 18 | 0.005 % |
| 2025-02 | 323 904 | 26 342 | 8.133 % |
| 2025-03 | 358 608 | 53 001 | 14.780 % |
| 2025-04 | 347 040 | 45 730 | 13.177 % |
| 2025-05 | 358 608 | 17 553 | 4.895 % |
| 2025-06 | 347 040 | 30 466 | 8.779 % |
| 2025-07 | 358 608 | 40 574 | 11.314 % |
| 2025-08 | 358 608 | 33 547 | 9.355 % |
| 2025-09 | 362 208 | 40 388 | 11.150 % |
| 2025-10 | 383 904 | 48 299 | 12.581 % |
| 2025-11 | 371 952 | 57 553 | 15.473 % |
| 2025-12 | 393 168 | 53 443 | 13.593 % |
| 2026-01 | 395 856 | 58 089 | 14.674 % |
| 2026-02 | 371 280 | 48 617 | 13.094 % |
| 2026-03 | 428 976 | 72 454 | 16.890 % |
| 2026-04 | 427 680 | 63 541 | 14.857 % |
| 2026-05 | 441 936 | 87 991 | 19.910 % |
| 2026-06 | 433 056 | 67 116 | 15.498 % |
| 2026-07 | 448 032 | 63 608 | 14.197 % |
| 2026-08 | 450 864 | 75 186 | 16.676 % |
| 2026-09 | 440 208 | 70 433 | 16.000 % |
| 2026-10 | 341 088 | 49 490 | 14.509 % |

**3. Hora de publicação.** As cópias arquivadas acima têm `Last-Modified` de D às horas da tabela 1 (BRT). Os arquivos mensais do `fetch` (só a última gravação; não dão a hora da primeira publicação de cada dia):

| arquivo | Last-Modified (BRT) | baixado (UTC) | tamanho | sha256 |
|---|---|---|---|---|
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2024_04.parquet` | 2026-10-05 12:34:19 | 2026-10-24T20:46:49+00:00 | 3.22 MB | `81ad49db595c7647e46a6fb310bdc2d94108c18df8df92709f9c858bb5f83337` |
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2024_05.parquet` | 2026-10-05 12:37:09 | 2026-10-24T20:46:50+00:00 | 3.38 MB | `b64e1754a8b857644e01e4d65a286ffe6941684856b1d8fade8f9ab20b1cd1aa` |
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2024_06.parquet` | 2026-10-05 12:40:04 | 2026-10-24T20:46:50+00:00 | 3.44 MB | `5ee9c525357d0ac8a3426802bd3abae34cb170ca9934860d8e1003cf84299bcf` |
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2024_07.parquet` | 2026-10-05 12:43:00 | 2026-10-24T20:46:53+00:00 | 3.67 MB | `677dce64bbe40bf9a31b8696be6677125b5d8a162be5dcf057879fe9eb5e38c2` |
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2024_08.parquet` | 2026-10-05 12:46:04 | 2026-10-24T20:46:54+00:00 | 3.71 MB | `fb5b71924590bc343aa43d8294c330ae95e403e505c3674a37b804057aa75d2d` |
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2024_09.parquet` | 2026-10-05 12:49:16 | 2026-10-24T20:46:55+00:00 | 3.76 MB | `992c2955282aa01157c6ab7641b6a8e046156aeed62f280864417c90131c9449` |
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2024_10.parquet` | 2026-10-05 12:52:29 | 2026-10-24T20:46:56+00:00 | 4.19 MB | `9e773a1aa366a7a258f61711420bf3510cd179dd3e1318b97f9737e935862632` |
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2024_11.parquet` | 2026-10-05 12:55:48 | 2026-10-24T20:46:57+00:00 | 4.25 MB | `55f83cb60beef7795cb575ee15c45a7d6372617aeff401b068daf69c8dabad79` |
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2024_12.parquet` | 2026-10-05 12:59:10 | 2026-10-24T20:46:57+00:00 | 4.54 MB | `3572bec44ca5c4d606839ef90e78967bedd09d0fd0233d23f507fa932318263c` |
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2025_01.parquet` | 2026-09-11 14:46:36 | 2026-10-24T20:46:58+00:00 | 4.79 MB | `6a0ec9d72ed3d6d449265b84197e953300aaa6d3f477ded45bf1babd6bf0cc5a` |
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2025_02.parquet` | 2026-09-11 14:50:27 | 2026-10-24T20:46:59+00:00 | 4.37 MB | `3569b9e0e02e8c1c15655583c543d032613be109fbf61c5945b5ad5a34466557` |
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2025_03.parquet` | 2026-09-11 14:54:00 | 2026-10-24T20:47:00+00:00 | 4.61 MB | `8ebaf8a03f4e106faaa22df41ef701fd36f3c35ec4e6f04f0122e0cdbe760a21` |
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2025_04.parquet` | 2026-09-11 14:57:52 | 2026-10-24T20:47:01+00:00 | 4.36 MB | `71a212b7d6a6836d97f724fb59448b07a7d1c4268f5e507e310a17184a96904d` |
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2025_05.parquet` | 2026-09-11 15:01:41 | 2026-10-24T20:47:01+00:00 | 4.33 MB | `e65d7263c2a81bf50a1ff66a270a2088d1e56b922bc2701f5b27ce6f05f2522a` |
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2025_06.parquet` | 2026-09-11 15:05:34 | 2026-10-24T20:47:02+00:00 | 4.23 MB | `18d11198b0a8702c1c2583befb0f73c6823129f1a8c34c8e2626c5f32913916f` |
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2025_07.parquet` | 2026-09-11 15:09:21 | 2026-10-24T20:47:03+00:00 | 4.37 MB | `2b5272f3a68043cdb93da0d358c4dca7e4d919d1e1d850333209d484342d44d2` |
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2025_08.parquet` | 2026-09-11 15:13:15 | 2026-10-24T20:47:04+00:00 | 4.41 MB | `985b68bd3886ecee1d3c04bef7d442d66927b758c9b740371277e3d789c0a1e2` |
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2025_09.parquet` | 2026-09-10 19:12:21 | 2026-10-24T20:47:05+00:00 | 4.74 MB | `81c46d7128ec18653be28a8ab0983e928a972d541b5ece3bcd39a5a25a5e90b5` |
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2025_10.parquet` | 2026-09-10 19:15:58 | 2026-10-24T20:47:06+00:00 | 5.15 MB | `da5f9946ae8ec9114059cbd1a0e6cfca11064bb0750e241f0160d0790fc77b37` |
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2025_11.parquet` | 2026-09-10 19:19:46 | 2026-10-24T20:47:06+00:00 | 5.05 MB | `9652c8af2a3aa42f4f6cb6ddae443ee4752b0e767a5e5457b26138e1cc39a112` |
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2025_12.parquet` | 2026-09-10 19:23:41 | 2026-10-24T20:47:07+00:00 | 5.41 MB | `611469b7902cf177f57e50a61c463d7deb8683a7b6dd3f0c99facd70ee65d7f6` |
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2026_01.parquet` | 2026-09-08 14:01:09 | 2026-10-24T20:47:08+00:00 | 5.52 MB | `b7df86f64ef0cc3ae4587fee260f1c367f24dd7ff8bbbd65e640620b75608e37` |
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2026_02.parquet` | 2026-09-08 14:05:10 | 2026-10-24T20:47:09+00:00 | 4.83 MB | `92ffa83f739ad5963a6203f7f2174edc51f99734da6cc1f0f3f6aa52cef71b2c` |
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2026_03.parquet` | 2026-09-08 14:08:54 | 2026-10-24T20:47:10+00:00 | 5.50 MB | `aef5e01e3db0ead7454dd241303a857223300d853398cba27eb4b2404ab86871` |
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2026_04.parquet` | 2026-09-08 14:13:11 | 2026-10-24T20:47:11+00:00 | 5.35 MB | `9f096a605f666e263578503c13d8a49664b0b65e594c326961bdfdfa190e94f7` |
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2026_05.parquet` | 2026-09-08 14:17:20 | 2026-10-24T20:47:12+00:00 | 5.43 MB | `eaff990aa73023a5bca3c8a0abba98b8f1e8d9ab638b9ca0835ed117b216ef3e` |
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2026_06.parquet` | 2026-09-08 14:21:41 | 2026-10-24T20:47:13+00:00 | 5.35 MB | `53e72cb1447e53c3e79654ee4bc15ed41481b619f9c45c8f13114cc23325fb19` |
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2026_07.parquet` | 2026-09-08 14:25:56 | 2026-10-24T20:47:14+00:00 | 5.30 MB | `b483b22d155de9b082aff3bd4c9f78b862256fb0557a6c517e5af07ef7c1dba0` |
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2026_08.parquet` | 2026-09-30 19:11:27 | 2026-10-24T20:47:15+00:00 | 5.41 MB | `1da8cf4e61646dc80df1be7309beeb0163db0f8ca73a5055fba1a8f23eaaff27` |
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2026_09.parquet` | 2026-10-24 12:10:09 | 2026-10-24T20:47:16+00:00 | 5.47 MB | `2e9d9b84616036868c59cb5869ea82f04cd9fd1655278c5653cc52a1cbf9a159` |
| `RESTRICAO_COFF_FOTOVOLTAICA_DETAIL_2026_10.parquet` | 2026-10-24 12:06:36 | 2026-10-24T20:47:16+00:00 | 4.83 MB | `bae9e21a2b326508ec928a1abd74421f7f0e1a45e276f8e6c00a95b2e8f9776d` |

### Insumos e verificações

- Histórico consolidado (`data/raw/ons_detail_sol/`, sha256 na tabela 3 acima): 11 508 288 linhas de usina × meia hora do NE, 11 508 288 casadas com o SIGA (100.00 %), 9 552 498 válidas; usinas sem casamento: 0 (); peso total do SIGA casável 23660 MW (todas as UFV do Brasil no SIGA, não só as do NE no ONS). Meias horas do NE 44 928 (2024-04-01 00:00:00..2026-10-23 23:30:00), 6247 NaN pela regra dos 50 %.
- SIGA local sha256 `60de2b32e25a67bc8708f649f3848b13ba602f6edc3823a5483405f07a0a5540`.
- P contra o cache de produção: 17622 linhas, 0 faltantes, max |Δ| = 0.00e+00 → reproduz.
- 7738 horas pontuadas (`clearsky_ghi` > 0) em 646 dias de emissão; 60 features em P e 65 em S e Sp.
- Fração NaN das colunas na janela: `obs_irr_d1` 0.00 %, `obs_kt_d1` 0.00 %, `obs_err_gfs_d1` 0.29 %, `obs_err_ifs_d1` 0.29 %, `obs_err_icon_d1` 0.29 %; no treino do último ajuste de S (22343 linhas): `obs_irr_d1` 641, `obs_kt_d1` 641, `obs_err_gfs_d1` 686, `obs_err_ifs_d1` 686, `obs_err_icon_d1` 686.
- Proveniência: código `7d796ae9334f` (script sem alteração local: vale), lightgbm 4.7.0, pandas 3.0.6, numpy 2.5.4, `OMP_NUM_THREADS` = 3.
- Carga média (1, 5, 15 min) no início 5.6, 5.4, 5.1 e no fim 5.8, 5.5, 5.2.

### Braços (CRPS completo em MW; RMSE da mediana da grade em MW; cobertura do intervalo entregue)

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|---|
| P | 495.0 | 937.6 | 0,487 | 0,800 | 0,800 | 2244 | 0,0077 |
| S | 499.1 | 946.4 | 0,492 | 0,800 | 0,800 | 2260 | 0,0067 |
| Sp | 495.8 | 942.9 | 0,487 | 0,799 | 0,799 | 2253 | 0,0088 |

| comparação | CRPS (IC 95 %) | RMSE q50 (IC 95 %) | CRPS 2025 | CRPS 2026 (IC 95 %) | RMSE 2026 (IC 95 %) |
|---|---|---|---|---|---|
| S vs P | -0,82 % [-1,73; +0,06] | -0,94 % [-1,93; -0,05] | -1,56 % | +0,08 % [-1,24; +0,98] | -0,21 % [-1,71; +0,94] |
| S vs Sp | -0,67 % [-1,68; +0,53] | -0,38 % [-1,57; +0,78] | -0,56 % | -0,81 % [-2,42; +0,44] | -0,61 % [-2,34; +0,82] |
| Sp vs P | -0,15 % [-1,30; +0,73] | -0,56 % [-1,72; +0,52] | -1,00 % | +0,89 % [-0,67; +2,33] | +0,39 % [-1,16; +1,97] |

### Portão G104

- 1 S contra P com IC 95 % > 0: não vale
- 2 S contra Sp com IC 95 % > 0: não vale
- 3 item 6: ganho de S contra P em 2026 ≥ 0: vale
- 4 RMSE do q50 de S contra P ≥ 0: não vale
- 5 cobertura 0,80 ± 0,02 e PIT ≤ P + 0,01: vale
- 6 P bit a bit com o cache: vale

**Resultado de G104:** **não vale** → descritiva. Nada é declarado por este estudo; nenhuma sombra antes de ≥ 30 dias de paridade da cópia das 12:07 com o histórico e de o arquivo diário rodar antes das 13:00.

<!-- G104 {"family": false, "holds": false, "items": {"1_vs_P": false, "2_placebo": false, "3_item6": true, "4_rmse": false, "5_calib": true, "6_equality": true}, "label": "descritiva"} -->

### Checagem do item 6 da política (contra a produção, P)

Recorte 2026-01-01..2026-10-12: S contra P CRPS +0,08 % [-1,24; +0,98], RMSE -0,21 % [-1,71; +0,94]. Entraria na família: não.

### Métricas padrão contra o ONS (descritivas, `standard_metrics.py`, só horas de sol pontuadas)

NMAE e NRMSE do q50 em % da capacidade SIGA da data-alvo; corte = corte do NE > 1 % da capacidade; diferenças em pontos percentuais com IC 95 % de bloco de 7 dias (negativo = o primeiro erra menos). O `val_programado` sai depois da emissão.

| horas | dias | métrica | P | S | Sp | ONS prev | ONS prog | S − P | S − prog | P − prog |
|---|---|---|---|---|---|---|---|---|---|---|
| todas | 644 | NMAE | 6,71 [6,41; 7,05] | 6,77 [6,46; 7,11] | 6,75 [6,42; 7,08] | 12,67 [11,72; 13,63] | 5,96 [5,70; 6,30] | +0,06 [-0,01; +0,13] | +0,82 [+0,48; +1,08] | +0,76 [+0,40; +1,02] |
| todas | 644 | NRMSE | 9,03 [8,58; 9,52] | 9,12 [8,66; 9,61] | 9,10 [8,60; 9,63] | 18,22 [16,99; 19,38] | 8,07 [7,68; 8,54] | +0,09 [-0,00; +0,18] | +1,06 [+0,59; +1,41] | +0,96 [+0,50; +1,33] |
| com corte | 618 | NMAE | 7,62 [7,23; 8,04] | 7,69 [7,31; 8,11] | 7,66 [7,25; 8,12] | 16,17 [15,10; 17,21] | 6,73 [6,38; 7,19] | +0,06 [-0,02; +0,15] | +0,95 [+0,49; +1,35] | +0,89 [+0,40; +1,29] |
| com corte | 618 | NRMSE | 9,88 [9,34; 10,47] | 9,99 [9,46; 10,57] | 9,96 [9,41; 10,59] | 21,28 [20,04; 22,39] | 8,86 [8,35; 9,45] | +0,11 [+0,01; +0,22] | +1,13 [+0,52; +1,63] | +1,03 [+0,42; +1,52] |
| sem corte | 626 | NMAE | 4,45 [3,99; 4,83] | 4,50 [4,04; 4,86] | 4,49 [4,03; 4,90] | 3,95 [3,65; 4,26] | 4,02 [3,70; 4,35] | +0,05 [-0,04; +0,13] | +0,48 [+0,17; +0,71] | +0,43 [+0,13; +0,68] |
| sem corte | 626 | NRMSE | 6,43 [5,89; 6,85] | 6,47 [5,90; 6,86] | 6,48 [5,92; 6,93] | 5,52 [5,15; 5,90] | 5,64 [5,24; 6,05] | +0,04 [-0,12; +0,14] | +0,83 [+0,38; +1,15] | +0,79 [+0,33; +1,15] |

Horas por estado de corte: com 5518, sem 2220, sem dado 0.

### Descritivas (não decidem)

S contra P por tercil de `obs_kt_d1` (cortes 0.941 e 1.072):

- baixo (215 dias): CRPS -0,65 % [-2,31; +0,99].
- médio (215 dias): CRPS -0,34 % [-1,68; +1,06].
- alto (216 dias): CRPS -1,45 % [-3,08; -0,25].

Importância (ganho, três quantis) no último ajuste de S (mês 2026-10-01, 65 colunas): `obs_irr_d1` 0.5 % (posição 11), `obs_kt_d1` 0.2 % (posição 21), `obs_err_gfs_d1` 0.3 % (posição 15), `obs_err_ifs_d1` 0.2 % (posição 18), `obs_err_icon_d1` 0.1 % (posição 29); as oito maiores: `same_hour_d1` 74.4 %, `clearsky_ghi` 3.9 %, `nwp_ifs_shortwave_radiation_next_juazeiro` 3.5 %, `same_hour_d7` 3.1 %, `nwp_icon_shortwave_radiation_next_juazeiro` 2.9 %, `nwp_ifs_shortwave_radiation_next_caetite` 2.1 %, `doy_sin` 1.6 %, `nwp_icon_shortwave_radiation_next_caetite` 1.3 %.

## Desvio do pré-registro

Escrito em 2026-10-24, **antes** de qualquer número do portão e antes da paridade (o código e os testes só rodaram em dados sintéticos). A seção "## Pré-registro" não muda (sha256 `c7ddcc6115ae…a8d780d`). Nenhum desvio muda as colunas, os braços, as métricas ou o portão.

1. **O controle positivo do teste 1.** O texto pedia que corromper a meia hora de D−1 23:30 mudasse as cinco colunas de D. Pela regra das horas de sol (`clearsky_ghi` ≥ 50 W/m²), que o mesmo texto fixa, a hora 23 de D−1 é noite e nunca entra; o teste, como escrito, falharia com o código certo. O controle positivo corrompe, em vez dela, a **última hora de sol de D−1** (as duas meias horas), a mais nova que entra nas colunas, e confere que as emissões até D−1 não mudam. O limite do corte continua testado pelo envenenamento a partir de D 00:00 e pelo controle vermelho que lê D como D−1.
