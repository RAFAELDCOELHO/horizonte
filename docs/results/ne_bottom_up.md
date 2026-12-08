# A eólica do NE como soma de modelos por estado (H93)

## Pré-registro

Escrito em 2026-10-24 **antes** de qualquer código de modelagem por estado e de qualquer número desta hipótese. Nenhum modelo por estado foi ajustado, e nenhum CRPS, RMSE, cobertura, PIT, NMAE ou ganho de qualquer braço definido abaixo foi calculado. Os únicos números vistos são os já registrados em `standard_metrics.md` (H89), `external_benchmark.md` (H92), `ne_nwp_points.md` (H50) e `ne_per_nwp.md` (H91), citados abaixo, a capacidade ANEEL SIGA por estado e a checagem de dados "soma dos estados = agregado de produção" (seção Dados), que não envolve modelo nem previsão. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo (`scripts/shadow.py scoreboard`), com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** (item 7), antes do código de modelagem. Regra do sha256 do texto: da linha `## Pré-registro` até a linha anterior a `## Resultado` ou a `## Desvio do pré-registro` (a primeira que houver, ou o fim do arquivo), sem as quebras de linha finais (`algo_gate.prereg_sha`).

O estudo tem uma só parte, **H93a**, retrospectiva e de desenvolvimento, que decide só se a soma por estado vira candidata a sombra. Uma sombra prospectiva pediria o seu próprio pré-registro, por quem a declara (Tier 1).

### Origem da hipótese, e o que ela já viu

1. **A referência de fora.** Na H89/H92 (`standard_metrics.md`, `external_benchmark.md`), na eólica do NE o `val_programado` do ONS erra menos que a nossa D+1 em 22 de 22 meses; nas horas sem corte, NMAE 5,64 % da capacidade (nossa) contra 4,43 % (ONS). O ONS prevê **usina a usina** e soma; a produção usa **um** LightGBM quantílico sobre o agregado do NE com 3 sítios de NWP (Fortaleza, Mossoró, Caetité; `data.merge.TECH_SITES["eol"]`) e três NWPs (GFS, IFS 0,25°, ICON; H11).
2. **O que já foi testado e é diferente disto.** H50 (`ne_nwp_points.md`, sombra `ne_points`): 18 pontos de NWP (vento a 100 m) como 9 índices regionais **num modelo só**, sobre o alvo agregado; passou no desenvolvimento (CRPS completo +11,35 %). H91 (`ne_per_nwp.md`): um modelo por NWP, sem ganho na eólica. Aqui o que muda é o **alvo**: ele é desagregado por estado (a geração ONS por usina somada por `id_estado`), um modelo por estado, e a previsão do NE é a soma.
3. **O que não foi visto:** nenhum modelo foi ajustado sobre a série de um estado, e nenhuma soma de previsões por estado foi calculada.

### Hipótese

Na eólica do NE, a soma das medianas de um LightGBM quantílico de produção **por estado** (cada um com as features não-NWP de produção calculadas sobre a série do próprio estado, a `scale` do estado, os NWPs de produção e o vento a 100 m dos pontos de NWP em cache dentro do estado), com o calibrador de produção aplicado à série somada, reduz o CRPS completo da D+1 contra a produção agregada, e o ganho vem de cada estado ver o **seu** vento (placebo: os pontos trocados entre estados).

### Série

Só `ne_eol` (**m = 1**). Emissão em D 13:00 BRT, alvo D+1 00 a 23 h, UTC−3 (Fortaleza). A solar fica para outro registro. Sem série de controle.

### Dados

- **Fonte:** ONS dados abertos, `geracao-usina-2` (a mesma de `src/data/sources/ons.py` e do agregado de produção), os CSVs mensais `GERACAO_USINA-2_AAAA_MM.csv` de **2023-01 a 2026-10** (46 arquivos; 2023 é preciso para a `scale`, máximo móvel de 365 dias, já cheia em 2024-03-01, `NWP_TRAIN_START`). Baixados em 2026-10-24 por `scripts/experiments/ne_bottom_up.py --stage fetch` (só os hosts `dados.ons.org.br` e `ons-aws-prod-opendata.s3.amazonaws.com` podiam ser resolvidos e conectados), guardados como as linhas NE eólica em `data/raw/ons_by_state/ne_eol_AAAA-MM.parquet` (fora do git), com o sha256 de cada CSV e de cada parquet no manifesto `data/raw/ons_by_state/manifest.json`, sha256 **`494d2abfab77c827874fa2ba13ffb8a39b30000fc082de91f73af5a6e2dd24af`**. A tabela de sha256 por arquivo vai para a seção "Resultado".
- **As linhas:** exatamente as do agregado de produção (`ons.ingest_ons_frame`): sem MMGD (`cod_modalidadeoperacao` com "MMGD"), `id_subsistema = NE`, `nom_tipousina = EOLIELÉTRICA`.
- **A série de um estado:** `ons.to_hourly_generation` com `id_estado` no lugar do tipo (soma das usinas por instante, média dos instantes da hora), recortada em 0 **por estado**, índice UTC−3; uma hora sem linha do estado fica NaN (não observada). Um modelo por valor de `id_estado` presente: **BA, CE, PB, PE, PI, RN e SE** (7 estados; o Maranhão não aparece: as eólicas de lá estão no subsistema Norte do ONS, fora do agregado do NE). Média 2024-03-01..2026-10 em MW, só para dimensionar (não é número de previsão): BA 4573, RN 3672, PI 2041, CE 772, PB 488, PE 411, SE 8.
- **Checagem soma dos estados = agregado** (`--stage sumcheck`, antes deste registro; nenhum modelo): por hora, `|Σ estados − agregado|` sobre as horas do agregado de produção (`data/raw/ons/ne_eol`, 2023-01-01 00 h..2026-10-12 23 h). Tolerância declarada: **0,01 MW** por hora conta como "bate". Resultado: 33 144 horas, nenhuma sem soma; de 2023-01-01 a 2026-09-30 (32 856 horas) a soma **bate** em todas (|Δ| máx. 3,6e-12 MW); as **288 horas de 2026-10-01..2026-10-12 não batem** (todas; Δ = soma − agregado de −142,1 a +108,0 MW, média −51,5 MW, até cerca de 0,9 % do agregado): o ONS reescreveu o arquivo de outubro de 2026 depois que o cache de produção foi gravado (2026-10-13), e o baixado aqui é a versão revisada. Declarado: nas linhas de outubro de 2026 (dias de emissão 2026-10-01..2026-10-11) as features não-NWP dos estados vêm da versão revisada, as de P da versão do cache; o `y` pontuado é sempre o agregado de produção, em todos os braços, e nenhum treino vê outubro (o ajuste de outubro só usa alvos até 2026-09-30, onde a soma bate).
- **Pontos de NWP por estado:** os 18 pontos da H50 em cache (`data/raw/open_meteo_points/<modelo>/wpNN/`, `wind_speed_100m_previous_day1/2` de GFS, IFS 0,25° e ICON, 2024-03..2026-10), cada um no estado do seu `uf` (a UF dos parques da célula no SIGA, `ne_nwp_points.POINTS`): **RN** wp01, wp02, wp03, wp04, wp06, wp07; **PB** wp05; **PI** wp08, wp09, wp10, wp11; **BA** wp12..wp18. **CE, PE e SE não têm ponto em cache**: o modelo desses estados vê só os NWPs de produção, que já incluem o sítio de produção mais próximo do centroide da capacidade SIGA de cada um (Fortaleza para CE, a 30 km; Mossoró para PE, a 373 km, e para SE, a 625 km), declarado: nenhuma coluna nova para esses três estados.

### A receita (fixada aqui; mudar qualquer item é outro nome e outro registro)

1. **O quadro.** O construtor de produção `operational_d1.build_frames` (inclusive `assert_point_in_time`), com a série do estado no lugar do agregado e os blocos `NwpSpec` dos 18 pontos (vento a 100 m na hora-alvo, regra de versão de cada NWP, como na H50) somados às colunas NWP de produção; depois `drop_nwp_gaps` com a lista de features do braço (as linhas observadas com lacuna em alguma coluna usada saem do treino). As features não-NWP (`BASE_FEATURES`: `last_obs`, `mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1` e a `scale`) são as de produção, calculadas sobre a série do estado; `clearsky_ghi`, calendário e ENSO são os de produção. Caches de NWP lidos como estão (`NEML_NWP_OFFLINE=1`) e toda conexão de rede recusada na avaliação. Verificação: o mesmo construtor, com o agregado de produção, reproduz o quadro de produção (`recency_weights.ne_world`) nas colunas de P, `y` e `scale` (|Δ| máx. 0) — senão é defeito do estudo e o resultado não é lido.
2. **Os modelos.** `models.d1.D1QuantileModel` com `_PARAMS` sem ajuste, treino em `operational_d1.walk_forward` (refit mensal desde 2024-10; treino: `issue_date` ≥ `NWP_TRAIN_START` e `target_time` ≤ `obs_cutoff(m)`), um por estado e por braço.
3. **A soma.** Por linha (dia de emissão, hora) e por nível k ∈ {0,1; 0,5; 0,9}, `q_k^NE = Σ_estados q_k^estado` dos quantis **crus** em MW, nas linhas que todos os estados têm. Para a eólica o calibrador de produção (`mondrian_median_aci`, `s = 1`) usa só a mediana crua, então só a soma dos q0.5 entra na entrega.
4. **A entrega.** Sobre os quantis somados, o pós-processamento de produção do NE (`recency_weights.deliver_ne`): o calibrador de produção sobre os resíduos do **próprio braço** contra o `y` **agregado de produção** (não a soma dos estados), grade alinhada de 99 níveis, e mediana, intervalo e grade recortados a [0, capacidade SIGA do dia de emissão]. Cada braço tem a sua própria caminhada do conformal (aquecimento desde 2024-10-01).
5. **Parâmetros livres escolhidos com dados: 0.**

### Braços

Todos pontuados sobre as mesmas linhas (dia de emissão em 2025-01-01..2026-10-12, `y` agregado, q50, intervalo e grade densa finitos em **todos** os braços).

- **P** = produção recalculada pelo mesmo código (`recency_weights.ne_world` + `operational_d1.walk_forward`), que tem de reproduzir o cache de produção **bit a bit** (q0.1, q0.5 e q0.9 crus contra `operational_d1_preds_eol_b_mnwp.parquet`, |Δ| máx. **0**, nenhuma linha faltante; senão é defeito do estudo e o resultado não é lido).
- **U** (primário) = soma dos modelos por estado; features do estado s = as de produção (`BASE_FEATURES` sobre a série de s + as 45 colunas NWP de produção) + o vento a 100 m dos três NWPs nos pontos de s (3 colunas por ponto; nenhuma em CE, PE e SE).
- **Up** (placebo) = U com os pontos trocados entre os quatro estados que têm pontos, por rotação fixada aqui, na ordem da capacidade SIGA de 2026-10-01 (BA 11 832, RN 10 726, PI 4 396, PB 1 234 MW): **BA ← pontos do RN, RN ← do PI, PI ← do PB, PB ← da BA**; nenhum estado fica com os seus. CE, PE e SE ficam como em U. Mantém o número de modelos, a desagregação e a presença de colunas de vento de pontos (o número de colunas por estado muda com o estado de origem); tira a correspondência entre o vento e o estado.
- **U0** (descritivo) = soma dos modelos por estado só com as features de produção (sem pontos): mede a desagregação sozinha, com a mesma informação de NWP que P.
- **A** (descritivo) = um modelo só, sobre o agregado de produção, com as features de produção + o vento a 100 m dos 18 pontos (54 colunas): a mesma informação de U num modelo agregado (perto da H50, que usou índices regionais).
- **U+P** (descritivo) = média por nível dos quantis crus de U e de P, ordenada, com o calibrador de produção por cima.

**Leitura de atribuição declarada (descritiva, não decide):** U contra P mistura dois efeitos, a desagregação do alvo e o vento dos pontos (que a H50 já mostrou ajudar o agregado). U0 contra P isola a desagregação; U contra A compara a soma por estado com o modelo agregado que vê os mesmos pontos. Se G93 valer mas U contra A ≤ 0, o ganho é dos pontos, não da soma por estado, e o relato dirá isso.

### H93a: retrospectiva (desenvolvimento, sem veredito)

#### Janela e métricas

Dias de emissão **2025-01-01..2026-10-12**, walk-forward com refit mensal (nenhum ajuste vê o mês que pontua).

- **Primária:** ganho relativo do **CRPS completo** (99 níveis, grade alinhada) de U contra P, `1 − CRPS_U / CRPS_P`, IC de bloco móvel de 7 dias (1000 sorteios, semente 0, `algo_gate.block_skill_ci`) a **95 %** (m = 1).
- **Secundárias:** ganho do RMSE da mediana da grade (IC 95 %, `models.d1.block_bootstrap_skill`); cobertura do intervalo de 80 % entregue; largura; P(y ≤ q50); PIT de 10 classes; por ano; U contra Up (CRPS, IC 95 %).
- **Descritivas (não decidem):** U0, A e U+P contra P; U contra U0 e contra A; Up contra P; por estado, a média e o RMSE da mediana crua de U, Up e U0 contra a série do próprio estado.
- **Definição padrão (descritiva, reusa `scripts/experiments/standard_metrics.py`):** NMAE e NRMSE em % da capacidade no momento (curva ANEEL SIGA) da mediana da grade de todos os braços e do ONS `val_previsao` e `val_programado` (`standard_metrics.ne_ons`, mapeamento congelado da H61), nas linhas pontuadas em que o ONS existe, em todas as horas, com corte e sem corte (corte > 1 % da capacidade), IC 95 % de bloco de 7 dias, e as diferenças U − P, U − `val_previsao`, U − `val_programado` e P − `val_programado`. Não entram no portão (bater o ONS seria outra hipótese).
- **Custo:** o tempo de parede de cada walk-forward e o tempo médio por ajuste mensal de P e de cada modelo por estado; o custo de U por refit mensal é a soma dos estados. Carga média (`os.getloadavg`) no início e no fim. Máquina compartilhada (emissão de produção e outras frentes ao lado), `nice -n 15`, 3 threads: ordem de grandeza, não benchmark.

#### Portão G93 (vira candidata a sombra?)

Calculado por `scripts/experiments/ne_bottom_up.py --stage describe`. Vale se, ao mesmo tempo:

1. **CRPS completo contra a produção:** ganho de U contra P com limite inferior do IC 95 % > 0;
2. **Placebo:** ganho de CRPS de U contra Up com limite inferior do IC 95 % > 0;
3. **Item 6:** estimativa pontual do ganho de CRPS de U contra P em 2026-01-01..2026-10-12 ≥ 0;
4. **RMSE da mediana:** ganho pontual de U contra P ≥ 0;
5. **Calibração:** cobertura do intervalo de 80 % entregue de U em **0,80 ± 0,02**;
6. **Igualdade:** P reproduz o cache de produção (|Δ| máx. 0, sem linha faltante) **e** o construtor com pontos reproduz o quadro de produção nas colunas de P (|Δ| máx. 0).

Não há ganho mínimo além do IC > 0. Se G93 vale, U é **candidata a sombra** (rótulo máximo; nada é declarado por este estudo). Se não vale, fica **descritiva**. O resultado é gravado na seção "Resultado" por commit, antes de qualquer declaração.

### Vazamento: testes exigidos antes de qualquer número

Todos vistos primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_ne_bottom_up.py`:

1. **Envenenamento do futuro.** Em quadros sintéticos de dois estados, mudar o `y` das linhas com `target_time` > `obs_cutoff(m)` e as features das linhas de dias de emissão posteriores ao mês m não muda as previsões do mês m de nenhum estado nem a soma (tolerância zero). Controle vermelho: um ajuste sem o filtro `target_time ≤ corte` é apanhado.
2. **Oráculo da série por estado.** Um trecho de `geracao-usina-2` feito à mão (MMGD, outro subsistema e solar que saem; duas meias horas que viram média; um estado com valor negativo recortado a 0): valores literais por estado, e a soma contra o agregado de `ons.ingest_ons_frame` com a diferença literal esperada.
3. **Oráculo da soma.** A soma por nível de dois estados com valores literais, só nas linhas que os dois têm; o `y` de cada linha é o do agregado de P.
4. **Pontos e placebo.** Cada ponto no estado do seu `uf` (mapa literal); a rotação é uma permutação sem ponto fixo; uma ordem que não seja a dos estados com pontos é recusada.
5. **Rede.** Só os hosts do ONS resolvem, e só os endereços que eles devolveram conectam (um IP literal não passa).

### Família de Holm da promoção (política do ledger, item 6)

A incumbente equivalente é a produção da eólica do NE. U só entra na família de promoção se vencer P no recorte 2026-01-01..2026-10-12 com IC 95 % de bloco de 7 dias > 0 em CRPS completo **e** em RMSE da mediana (o recorte é desenvolvimento já visto por outros diagnósticos, declarado). Entrando, m passa a m + 1; sem isso, U fica descritiva e m não muda. Este estudo só relata; quem declara é o Tier 1.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12 (inclusive o G93); U0, A, U+P, os recortes por ano, por estado e por estado de corte e a definição padrão (descrevem, não decidem); qualquer variante derivada depois de ver resultado (outros agrupamentos de estados, modelos por usina ou por conjunto, pesos, hiperparâmetros por estado, mais pontos, outra rotação do placebo): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda `src/`, `config/`, os workflows, o site, `forecast_daily`, a receita ou o calibrador de produção, nem nenhum artefato de `data/operational/`. Os modelos por estado vivem só no script do estudo. Não declara sombra e não aparece no site, nos endpoints nem em produto nenhum. Não lê o Open-Meteo pela rede.

### Fora do escopo

A solar do NE; as usinas (Cacimbas, Malhadinha); modelos por usina ou por conjunto; pontos novos de NWP (baixar mais pontos); o IFS ENS, o AIFS e o IFS de 9 km; a semana e a manhã.

### Leituras que o registro deixa ao código

- O nome dos arquivos de saída (`data/processed/ne_bottom_up/`) e do `gate.json`.
- A forma exata das tabelas do relato (definição padrão, por estado, custo).

### Como rodar

```
PYTHONPATH=src:scripts:scripts/experiments nice -n 15 .venv/bin/python scripts/experiments/ne_bottom_up.py --stage fetch
PYTHONPATH=src:scripts:scripts/experiments .venv/bin/python scripts/experiments/ne_bottom_up.py --stage sumcheck
NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 .venv/bin/python scripts/experiments/ne_bottom_up.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/ne_bottom_up.py --stage describe` em 2026-10-24. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a soma por estado vira candidata a sombra (portão G93), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do pré-registro (`tests/experiments/test_ne_bottom_up.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número. Caches de NWP lidos como estão (`NEML_NWP_OFFLINE=1`) e toda conexão de rede recusada.

### Dados e verificações

- Manifesto `data/raw/ons_by_state/manifest.json` sha256 `494d2abfab77c827874fa2ba13ffb8a39b30000fc082de91f73af5a6e2dd24af` (46 arquivos mensais, 2023-01..2026-10). Estados: BA, CE, PB, PE, PI, RN, SE.
- Soma dos estados contra o agregado de produção (`data/raw/ons/ne_eol`), 2023-01-01 00:00:00-03:00..2026-10-12 23:00:00-03:00: 33144 horas, 0 sem soma, 288 com |Δ| > 0,01 MW (todas em 2026-10-01..12, o arquivo que o ONS reescreveu depois do cache de produção; ver o registro), 286 com |Δ| > 1 MW, |Δ| máx. 142,1 MW, médio 0,50 MW.
- Determinismo contra a execução anterior (os quantis crus gravados em `data/processed/ne_bottom_up/` pela rodada antes desta), max |Δ| por braço: P 0.0e+00, A 0.0e+00, U 0.0e+00, Up 0.0e+00, U0 0.0e+00, U+P 0.0e+00.
- Procedência: o rascunho deste script já existia, não commitado e sem nenhum modelo ajustado, quando o pré-registro foi commitado (51d5a96); antes do registro só rodaram o download e a checagem da soma (sem modelo), como o registro declara. Código e testes no commit 4efc8d5; depois dele só mudaram o relato (atribuição, determinismo, formato dos números).
- P contra o cache de produção: 17622 linhas, 0 faltantes, max |Δ| = 0.00e+00. Construtor com os pontos (o quadro de A) contra o quadro de produção nas colunas de P, `y` e `scale`: 22631 linhas, max |Δ| = 0.00e+00.
- 15414 horas pontuadas em 646 dias de emissão (as linhas que todos os braços têm). Linhas cruas por braço: P 17622, A 17622, U 17622, Up 17622, U0 17622, U+P 17622. Features: P 60, A 114.
- Pontos por estado (U): BA wp12, wp13, wp14, wp15, wp16, wp17, wp18; PB wp05; PI wp08, wp09, wp10, wp11; RN wp01, wp02, wp03, wp04, wp06, wp07. Placebo (Up): BA ← wp01, wp02, wp03, wp04, wp06, wp07; RN ← wp08, wp09, wp10, wp11; PI ← wp05; PB ← wp12, wp13, wp14, wp15, wp16, wp17, wp18.

### Braços (CRPS completo em MW; RMSE da mediana da grade em MW; cobertura do intervalo entregue)

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|---|
| P | 1121.7 | 2106.9 | 0,614 | 0,803 | 0,803 | 5032 | 0,0380 |
| U | 965.5 | 1861.0 | 0,631 | 0,799 | 0,799 | 4257 | 0,0414 |
| Up | 1064.6 | 2011.5 | 0,623 | 0,803 | 0,803 | 4764 | 0,0363 |
| U0 | 1119.2 | 2113.6 | 0,625 | 0,803 | 0,803 | 5035 | 0,0407 |
| A | 982.1 | 1890.0 | 0,608 | 0,798 | 0,798 | 4337 | 0,0361 |
| U+P | 979.3 | 1867.6 | 0,631 | 0,801 | 0,801 | 4330 | 0,0460 |

### Ganhos de CRPS completo e de RMSE da mediana (IC 95 % de bloco de 7 dias)

| comparação | CRPS | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2025 | RMSE 2026 |
|---|---|---|---|---|---|---|
| U vs P | +13,93 % [+9,50; +18,11] | +13,55 % | +14,47 % [+9,16; +19,24] | +11,67 % [+6,93; +16,25] | +10,65 % | +13,16 % [+7,50; +18,98] |
| U vs Up | +9,31 % [+5,03; +12,99] | +9,30 % | +9,34 % [+4,84; +13,94] | +7,49 % [+3,28; +11,56] | +7,06 % | +8,13 % [+3,69; +12,91] |
| Up vs P | +5,09 % [+3,10; +7,16] | +4,68 % | +5,66 % [+2,89; +8,11] | +4,53 % [+2,39; +6,76] | +3,87 % | +5,48 % [+2,58; +8,22] |
| U0 vs P | +0,22 % [-2,07; +2,47] | +0,36 % | +0,03 % [-2,52; +2,49] | -0,32 % [-2,81; +2,10] | -0,59 % | +0,06 % [-2,19; +2,85] |
| U vs U0 | +13,74 % [+8,33; +18,16] | +13,24 % | +14,45 % [+9,29; +19,23] | +11,95 % [+6,53; +17,02] | +11,18 % | +13,11 % [+7,31; +18,59] |
| A vs P | +12,44 % [+7,37; +16,86] | +12,23 % | +12,74 % [+7,40; +17,36] | +10,29 % [+4,36; +15,67] | +9,55 % | +11,38 % [+5,36; +16,58] |
| U vs A | +1,70 % [-0,14; +3,51] | +1,49 % | +1,99 % [-1,01; +5,20] | +1,54 % [-0,76; +3,83] | +1,22 % | +2,02 % [-0,89; +5,08] |
| U+P vs P | +12,70 % [+10,44; +14,84] | +11,94 % | +13,77 % [+10,90; +16,37] | +11,36 % [+8,64; +13,90] | +10,48 % | +12,63 % [+9,43; +15,90] |

### Por estado (descritivo: a mediana crua de cada modelo contra a série do próprio estado, desenvolvimento)

| estado | horas | média (MW) | RMSE U | RMSE Up | RMSE U0 |
|---|---|---|---|---|---|
| BA | 15414 | 4668 | 1223.8 | 1340.1 | 1341.0 |
| CE | 15414 | 744 | 254.9 | 254.9 | 254.9 |
| PB | 15414 | 480 | 133.6 | 146.3 | 149.7 |
| PE | 15414 | 402 | 126.5 | 126.5 | 126.5 |
| PI | 15414 | 2024 | 522.9 | 615.2 | 655.1 |
| RN | 15414 | 3629 | 840.1 | 941.4 | 948.6 |
| SE | 15414 | 8 | 2.0 | 2.0 | 2.0 |

### Portão G93

| item | NE eólica |
|---|---|
| 1 CRPS completo de U contra P, IC 95 % > 0 | vale |
| 2 U contra Up, IC 95 % > 0 | vale |
| 3 item 6: ganho em 2026 ≥ 0 | vale |
| 4 RMSE da mediana ≥ 0 | vale |
| 5 cobertura de U 0,80 ± 0,02 | vale |
| 6 P bit a bit com o cache e o construtor com pontos = o de produção | vale |

**Resultado de G93: vale.** U contra P, CRPS completo +13,93 % [+9,50; +18,11] (IC 95 %), 2026 +14,47 % [+9,16; +19,24], RMSE da mediana +11,67 % [+6,93; +16,25]; U contra Up +9,31 % [+5,03; +12,99]; cobertura de U 0,799. A soma por estado é **candidata a sombra** (rótulo máximo; nada declarado).

**Leitura de atribuição (declarada no registro; descritiva, não decide):** a desagregação sozinha, U0 contra P, +0,22 % [-2,07; +2,47]; os mesmos pontos num modelo agregado, A contra P, +12,44 % [+7,37; +16,86]; U contra A +1,70 % [-0,14; +3,51]; os pontos do estado errado, Up contra P, +5,09 % [+3,10; +7,16]. U contra A tem estimativa positiva, mas o IC 95 % inclui 0: a maior parte do ganho de U contra P vem do vento dos pontos (a mesma informação da H50, sombra `ne_points`), e o que a soma por estado acrescenta a isso não se distingue de 0.

<!-- G93 true -->

### Família de Holm da promoção (relato)

Recorte 2026-01-01..2026-10-12, U contra P: CRPS +14,47 % [+9,16; +19,24], RMSE +13,16 % [+7,50; +18,98] → entra na família.

### Definição padrão (descritiva): NMAE e NRMSE em % da capacidade no momento, contra o ONS

Mediana da grade de cada braço, horas pontuadas em que o ONS existe, capacidade ANEEL SIGA do dia-alvo, corte > 1 % da capacidade (`standard_metrics`), IC 95 % de bloco de 7 dias.

| horas | dias | métrica | P | U | Up | U0 | A | U+P | ONS prev | ONS prog | U − P | U − prev | U − prog | P − prog |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| todas | 644 | NMAE | 5,08 [4,85; 5,35] | 4,41 [4,18; 4,74] | 4,83 [4,58; 5,10] | 5,06 [4,78; 5,35] | 4,47 [4,22; 4,83] | 4,48 [4,26; 4,74] | 5,71 [5,32; 6,14] | 3,61 [3,42; 3,80] | -0,67 [-0,91; -0,44] | -1,29 [-1,60; -0,97] | +0,81 [+0,50; +1,14] | +1,47 [+1,22; +1,75] |
| todas | 644 | NRMSE | 6,61 [6,30; 6,96] | 5,84 [5,47; 6,33] | 6,31 [5,99; 6,67] | 6,63 [6,27; 7,00] | 5,94 [5,51; 6,52] | 5,86 [5,55; 6,25] | 8,12 [7,47; 8,74] | 4,75 [4,49; 4,99] | -0,77 [-1,11; -0,44] | -2,28 [-2,72; -1,78] | +1,09 [+0,63; +1,58] | +1,86 [+1,50; +2,22] |
| com corte | 602 | NMAE | 4,82 [4,56; 5,14] | 4,59 [4,27; 4,99] | 4,62 [4,32; 4,93] | 4,73 [4,45; 5,05] | 4,62 [4,28; 5,07] | 4,47 [4,18; 4,81] | 6,31 [5,81; 6,84] | 3,24 [3,07; 3,42] | -0,23 [-0,47; +0,01] | -1,72 [-2,12; -1,34] | +1,35 [+1,00; +1,75] | +1,59 [+1,29; +1,91] |
| com corte | 602 | NRMSE | 6,39 [6,01; 6,78] | 6,16 [5,66; 6,71] | 6,16 [5,75; 6,58] | 6,32 [5,91; 6,70] | 6,24 [5,65; 6,95] | 5,98 [5,55; 6,43] | 9,04 [8,34; 9,79] | 4,26 [4,04; 4,51] | -0,22 [-0,56; +0,13] | -2,88 [-3,42; -2,30] | +1,91 [+1,38; +2,47] | +2,13 [+1,71; +2,56] |
| sem corte | 461 | NMAE | 5,64 [5,33; 5,99] | 4,05 [3,82; 4,28] | 5,28 [4,97; 5,64] | 5,76 [5,36; 6,24] | 4,16 [3,93; 4,37] | 4,51 [4,29; 4,73] | 4,43 [4,14; 4,69] | 4,40 [4,11; 4,66] | -1,59 [-1,95; -1,24] | -0,38 [-0,65; -0,12] | -0,35 [-0,61; -0,10] | +1,24 [+0,89; +1,65] |
| sem corte | 461 | NRMSE | 7,06 [6,67; 7,47] | 5,09 [4,79; 5,38] | 6,62 [6,25; 7,04] | 7,25 [6,74; 7,81] | 5,24 [4,93; 5,54] | 5,60 [5,35; 5,86] | 5,69 [5,29; 6,04] | 5,67 [5,26; 6,02] | -1,97 [-2,46; -1,51] | -0,60 [-0,94; -0,26] | -0,58 [-0,91; -0,24] | +1,39 [+0,98; +1,92] |

### Custo (tempo de treino)

Tempo de parede do walk-forward inteiro (um ajuste por mês, três boosters em paralelo, `n_jobs` = 1 cada) com `nice -n 15` numa máquina compartilhada com a produção e outras frentes; ordem de grandeza, não benchmark. Um estado sem pontos tem U = Up = U0 (ajustado uma vez).

| braço | features | ajustes | linhas fora por lacuna de NWP | total (s) | por ajuste (s) |
|---|---|---|---|---|---|
| P | 60 | 25 | 0 | 23 | 0,9 |
| A | 114 | 25 | 289 | 49 | 2,0 |
| U0_BA | 60 | 25 | 289 | 22 | 0,9 |
| U_BA | 81 | 25 | 289 | 33 | 1,3 |
| Up_BA | 78 | 25 | 289 | 30 | 1,2 |
| U0_CE | 60 | 25 | 289 | 21 | 0,8 |
| U0_PB | 60 | 25 | 289 | 20 | 0,8 |
| U_PB | 63 | 25 | 289 | 22 | 0,9 |
| Up_PB | 81 | 25 | 289 | 30 | 1,2 |
| U0_PE | 60 | 25 | 289 | 21 | 0,8 |
| U0_PI | 60 | 25 | 289 | 22 | 0,9 |
| U_PI | 72 | 25 | 289 | 26 | 1,0 |
| Up_PI | 63 | 25 | 289 | 23 | 0,9 |
| U0_RN | 60 | 25 | 289 | 21 | 0,9 |
| U_RN | 78 | 25 | 289 | 30 | 1,2 |
| Up_RN | 72 | 25 | 289 | 28 | 1,1 |
| U0_SE | 60 | 25 | 289 | 20 | 0,8 |

- U: 6,9 s por refit mensal (os 7 estados) contra 0,9 s do P (7,61×). Carga média (1, 5, 15 min) no início 5,1; 6,7; 6,4 e no fim 8,3; 8,0; 7,2.

### Arquivos baixados (sha256)

| mês | CSV (bytes) | sha256 do CSV | linhas NE eólica | sha256 do parquet |
|---|---|---|---|---|
| 2023-01 | 60.522.286 | `4cbf201f3800c5eb75fbdc3a99ab2f8a62672574a526276efce4406119bb036d` | 108936 | `e3f57136ad52ecce59d6c1409ddabe804cca1df540c5717a7b91b024c14ec6ca` |
| 2023-02 | 54.261.556 | `3c3b318f268248ec8c397c71f885172f6b2b292590f89b02eb32a54430a3b22b` | 97800 | `d08bccb5b0581df436d8631a9158a196647e2a57fe7433f59c2241a6486c7e0c` |
| 2023-03 | 60.328.455 | `7b3f569774b6f0b61b707265163dc29e25a129ba821cfec319cac317a7801ada` | 109464 | `4909b203fbfd9d355e2cdb90ae7a1c1612d8292b5d3116470b826d6c649b7adf` |
| 2023-04 | 58.840.299 | `b5bd1f6d49d1c7cedf629b13daf427ea715db406b42bf452a32252feb067f716` | 107280 | `e22fff42c7fbdfc6766b7757d4fe9dcf81db93ec5d5fd1cda931f175713a3ef9` |
| 2023-05 | 64.477.817 | `854009930b04fea079b9ebe0a8479bdb731984f0bb55085c70a584d9302a11ed` | 110856 | `d41a05fb4577bc8dc3e9b026e7c15533affec99b98053ccf7532157cc7cf23d7` |
| 2023-06 | 62.595.942 | `610e8a5418e2370d01c664565625c138266960c2fbfbe1fe57adfdce0ecf551b` | 107280 | `62d2cb506e2f0196868a8e1f2a5b8ec8a6cf62c066026b111af3bf4bc290cd72` |
| 2023-07 | 64.950.894 | `44eb41012bec53c43927001a0d63816a869bea8651f65367fb3b5a8ee9855951` | 111480 | `19c5d3c2aeeb254bc26118b1f2f77d5dc338925f7fc12fa4fec7747aa7ac5aba` |
| 2023-08 | 65.512.537 | `74cf056e38878a060f382f87ad7a34bba3ec260619d4ff9b10342d9b7e51247f` | 112344 | `a11d476c5d8f4b13483a3b24f567ccc0f0077831598a9d70bcc0b2b7720adbe6` |
| 2023-09 | 63.432.605 | `bb90aa47b2f80512e40dfd506973c2a2f4d7c0911f0c8cab0f5bba751a9405a4` | 108984 | `153a4b8ef72368d758b9dc4f7a3d6bde57df1cb9a88af90a502d2cacccec10e9` |
| 2023-10 | 65.827.046 | `23c167d8485812a3677204d2e9dec76bbc2653bbca6bc24372407024a64c757a` | 113832 | `3f5e4d48618885def5bd00c8f37023b03b7d476832a9caddb852bf75644b30fc` |
| 2023-11 | 63.657.594 | `6e02aa4615bd59f89d32610cda3038cf9261a146fb41b8d86b2042fe851978ba` | 110160 | `e52071bcaa50829bb322b9c2212462d7ff147b01b1e8eb1f8dc58e502199002f` |
| 2023-12 | 65.975.502 | `477f0474dba5b2febf3fd0f1ba1a5e7ae332cfe89c4465293861457c1fa2ede5` | 115728 | `9316e0c13e60ac78ef294632108a50c6bf8ab8b1912c1014dd3db3a2c52057d7` |
| 2024-01 | 66.077.960 | `bbec272ac08fe5190b0ee8826a976643a1489c8d71ef25b75ea319cc05367058` | 116184 | `f35ff480b090f7978c0efa4d142d14aa903ba0e067204d7b18c36d5c230ae64a` |
| 2024-02 | 62.389.440 | `4fe609a1a7208ffb05c522e5eeafcb66cc6c33f8e79a6c58790082b006524c9d` | 109272 | `382391207f32f65c43dae4bd652bcbe5fc9b3e696a812adca649fb02189245bf` |
| 2024-03 | 67.008.083 | `94499fd8ed4aa104f6605f35f4e8183b371de82eea71fd04a7d50cd5e35c697a` | 116808 | `11bde1769d42c20fe07d555f0d7928eeb227d0dc985528da5854a1bd0cd6181c` |
| 2024-04 | 65.098.799 | `b660f9dcaa18415b4a1c4d65aeaa13db0fa876f825928478c979ea4183f38c52` | 113040 | `23f706dc4cb460da900e4a96071969800bacb463001a28e62daca72c258fdf3a` |
| 2024-05 | 67.388.300 | `4874f8884d530fe09236315a57c0b454ec510441b7d1e8593fb6119d94c0d166` | 116808 | `f95c49b82dfe66bfb28cf896c392c041603db047f911e224f1720481595e3dde` |
| 2024-06 | 65.367.240 | `9d130a47ab2ae59c18dd1524f608c4966e3ee33e9939b66e4d4cc1406fded718` | 113160 | `a22e0922bd738a96497acaa915c90ffa529fe2a56b80ea5f1c5b7ef3e59f007e` |
| 2024-07 | 67.777.319 | `b2feb0d5f1522aa33cdfdc6d74fbf5af9833ff51774a7fcaa00f55244e1ed2ab` | 117912 | `f9358d1270b1a4059313c94b0713cbe029f6507624854033a8c6e65952ae9753` |
| 2024-08 | 67.964.590 | `8be9b316e124e74a7b4928f4fef96d8d3992c87eb658e83ca83a1ee5c94f4959` | 118296 | `1b930950c10514ce03b0256bba6061404cf77b7ac39e4c4e3209a5603c682b89` |
| 2024-09 | 65.749.753 | `9b3c46eada5fc6b77b5860fb9a6dd152eff2378c1c48a18b602f9abb6c90793d` | 114120 | `b935bbf82d78e75007a0e4bb7c72e85898d7253c5fa0979679daf5136d569453` |
| 2024-10 | 67.785.199 | `22c2d0770432f8830712767c55de308e4db367c9a5315beff36596e5b89b4096` | 114816 | `b6f3d924c277a78bdd605adadbb94dd7d4109f353d6f4dc2efe66453f1766a6e` |
| 2024-11 | 65.655.576 | `70f6b642998f88afca423d22a3443629507e5f4a57477dfda047d3230d5d3b54` | 109512 | `ac9e24c6c2985df04adfb9b487a333610047afdb8b9896a56a47c0e03782aeb9` |
| 2024-12 | 68.036.021 | `688515b968f93a9ff649322a0972ffcef5d9e5f92bbfc96fdddbc44cea58f7e2` | 113832 | `efda2a5370b5411038dd8f753a204b89901874a95edaa362e044cd78b98c8161` |
| 2025-01 | 67.916.532 | `f0b438ff0b37da269e70f3644046660aa1e365c5b26bdf5d22865919fee6470e` | 114432 | `12cc75dfb36672689de66eb7affeecad5def350fd13780e1dcbbabd2417ae375` |
| 2025-02 | 61.307.068 | `4ca2dcb9e1fac2c8d57aa69a861bee5b81f03afb910ba6fdad4c751db18304e4` | 102816 | `f1e613b32847b89ba7cda340054a80c80f16b418ebf351394bd4faa4707d6bf3` |
| 2025-03 | 67.911.449 | `b4f3a5d3a5e996a0bd14338526c8a14cda5661830811cd37837cc4797caf7979` | 113688 | `23e47b47a1d0562b5d5f311cbfbaefc7a6954267060cd82ea1519337506deabb` |
| 2025-04 | 66.586.060 | `7526dd1426a8e5020b595ba41c3c1d5d4a138395de05d84909113dfaf22ff255` | 110160 | `86a902a03885d0ea23382ecc90f05e892130898932706dca2a85207ecbb17872` |
| 2025-05 | 68.739.355 | `d461b78c0a0177d8da7ff3b9b38e0daefa9a302bb5a32dcc83e29bdf436bbdd0` | 113088 | `99ec0c4409a0d8bf060fbeb893e9ea8142322ef8e96cf8b47cf5381102d9f733` |
| 2025-06 | 66.634.138 | `0893ed9dffae48b1506a98a438c2f4d581ab1df5071558296437cafba97152de` | 109560 | `0b92d114625dba482c9ac3bac6d9173ce9ae475946071ff93e0a347787af7baa` |
| 2025-07 | 69.039.918 | `3dee1910c1e7bbf3d614f7447687a97451d81450ca418cee13d1916c00855489` | 113808 | `25539efe9be98e435627242660df958fb287f3b5ab706dec39f7071c7f9ed288` |
| 2025-08 | 69.011.679 | `6439bd8e696c5c7a31e744397d3ec0b1050aa60eb4210b4162fb819ca455bff0` | 113088 | `3e2ea7fcaee98a319b94d9117360763bf4c9ef7385226d3e4fa46e5dade521eb` |
| 2025-09 | 64.419.532 | `99cd4132e8eeb7176a475f78cd5a6fa37715a1b3f65c02f6224bd7b31c3af88f` | 109680 | `acbe2e02753cb86dd703140b516bbef9ded492bb5e49b7742628e58172da12df` |
| 2025-10 | 63.550.651 | `9d5ea40798aed0fbe6b0ea11467961d4670ab2345b168f269c4c49bea75701ff` | 110856 | `6c85459ed3af4d26401aa23445620d90f0f45db3d7ae6b384e2fec776cfce622` |
| 2025-11 | 61.891.309 | `96efb83c6f3cccd68412d339f5e752e818f88d5ef3d83c9179530bb9f13b39f1` | 107280 | `547a83d2466aac2c56462f5bf950cddb405e1efaf5a4445fde1d05bdb88880c2` |
| 2025-12 | 63.754.889 | `ac1f748ef6d0482fe3d4cd5ab858cecbf82d984b6d396713d727b2fbe35449ec` | 110856 | `2de20cda2a11f1eeab4129e94254fa953f84ff6ba6a6bae8cae8450da73e9c64` |
| 2026-01 | 64.892.398 | `6bfc7726f23560932c5e6e668ad73202338fe44783da2403c33915bcf3945a76` | 110856 | `ad05e66c72a115a335660c167d5465e10f6d2efcf42574c0279482a06490b8d4` |
| 2026-02 | 58.977.998 | `144b5681b867044c2db80e3aa190c6c26a22d66a35bc49b352501e81f6021236` | 99552 | `6dac59c4d81b9047bbe9cca0672fbb8764dc465bd38c36d9379bd0cc51e74268` |
| 2026-03 | 64.363.543 | `d5c2e3589a8226b9c2e9bbaca971fac1397898a63d664d00a909fa05bbcab4b5` | 110112 | `2786d02b031e0d8f73a623ad444135f80de058263428c20bd3f1a42894b9ccaf` |
| 2026-04 | 62.102.671 | `6624d441826d82547dba7da9ed7b49f2d75bc73d18dc81a8d9be89328f4f4dcf` | 106560 | `d2328716229b4115b572445ece2ecc552832911e4498403ba759d0a960bc9414` |
| 2026-05 | 70.872.586 | `d5baa7072eb0f716324c70153c797d0984bb60ea0ff219cbdb9cfa52d4946957` | 108624 | `7ec51a7295e3d959b48cfd53910221dd9b3321c0ec88124412ed921bc3e433b4` |
| 2026-06 | 66.745.382 | `f16ac24f0f14c7478740f580a06cd43f66529af0ad2c385039de89f8a33ca31b` | 105408 | `65c9a4c823db009cd1798b306a1062b46c7b91c9ff50ded85badb10ae84f2dcf` |
| 2026-07 | 69.225.463 | `e03acd1d754305b9ec0e812660ea99df75ccafd405ff3f503d217a223e3c44a1` | 110280 | `c546e58b6bffcf6cdb37453db2b0cc3d299e6510a1815512b62b3975531af6b2` |
| 2026-08 | 69.588.354 | `0d3b07c5b5d2b8f5763aadc3da5b1a976349075f6e1caba80b5d3c4ff3423323` | 110856 | `2bf7ea1ca1d363dbe40034aa40a8566ba0e94a783f9f67a24211cf7879e80c0c` |
| 2026-09 | 67.400.547 | `b770ee5d08a9dd86aa84b5960232da84bd75b0470374a414f34248dda01821fe` | 106752 | `2eecc3afeb1185178fe436ab4fa9e2df2fa8fdeccdf8542301c5d30a6c01dba5` |
| 2026-10 | 51.877.326 | `36173fa3aaa92478d78d16b63ecb3af81208e765f1ddba4c5c28c136010a0f4a` | 81696 | `4990f9e15a06051d7b31bab5775a7d24edd82ebdf33e9c9acf38bca4b74c84df` |
