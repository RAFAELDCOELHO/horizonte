# Índice de céu claro como alvo e restrição monotônica na radiação: solar do NE (H95)

## Pré-registro

Escrito em 2026-10-24 **antes** de qualquer código de estudo e de qualquer número desta hipótese. Nenhum modelo com o alvo de índice de céu claro ou com `monotone_constraints` foi ajustado no NE, e nenhum CRPS, RMSE, cobertura, PIT, NMAE ou ganho de qualquer braço definido abaixo foi calculado. Os únicos números vistos são os já registrados em `standard_metrics.md` (H89), `external_benchmark.md` (H92) e `ne_per_nwp.md` (H91), citados abaixo. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo (`scripts/shadow.py scoreboard`), com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** (item 7), antes do código. Regra do sha256 do texto: da linha `## Pré-registro` até a linha anterior a `## Resultado` ou a `## Desvio do pré-registro` (a primeira que houver, ou o fim do arquivo), sem as quebras de linha finais (`algo_gate.prereg_sha`).

O estudo tem uma só parte, **H95a**, retrospectiva e de desenvolvimento, que decide só se algum braço vira candidato a sombra. Uma sombra prospectiva pediria o seu próprio pré-registro, por quem a declara (Tier 1).

### Origem da hipótese, e o que ela já viu

1. **A referência de fora.** Na H92 (`external_benchmark.md`) a solar do NE tem WAPE de cerca de 16,7 %, contra 7 a 9,6 % dos TSOs europeus (Kazmi & Tao 2022); na H89 (`standard_metrics.md`), nas horas de sol sem corte, NMAE 4,45 % da capacidade (nós) contra 3,95 % (ONS `val_previsao`). A H91 (`ne_per_nwp.md`) passou na solar com a média de modelos por NWP (+1,30 % de CRPS completo) sem fechar a distância até o ONS nas horas sem corte. H87 (radiação do IFS ENS) e H53/H54 (índices de GHI/nuvem, precipitação/orvalho) falharam.
2. **A receita de fora.** Em previsão fotovoltaica, prever o índice de céu claro (a geração dividida pela geração de céu claro) em vez da potência é prática padrão: tira do alvo o ciclo diário e sazonal que é determinístico e deixa o modelo aprender só a atenuação pelas nuvens. E a restrição monotônica crescente na irradiância prevista impõe o sinal físico (mais radiação prevista, tudo o mais igual, não reduz a geração), um viés indutivo que regulariza o boosting.
3. **O que já foi testado e é diferente disto.** A produção (`models.d1.D1QuantileModel`) prevê `y / scale` (escala = máximo móvel de 365 dias, conhecido na emissão), e o céu claro de Haurwitz (`clearsky_ghi`, média dos sítios no meio da hora, `data.operational.clearsky_ghi`) só entra como **feature**; `smart_persistence` usa o índice de céu claro como **baseline**, não como alvo; `kt_d1` é o índice do dia anterior como feature. H78 (`sol_twostage.md`, potencial × retenção) decompõe o corte, não o céu claro. Nenhuma linha do ledger testou o índice de céu claro como **alvo** nem `monotone_constraints` (busca no ledger em 2026-10-24).
4. **O que não foi visto:** nenhum modelo dos braços abaixo foi ajustado, e nenhuma distribuição de `y / (scale × c)` foi olhada.

### Hipótese

Na D+1 da solar do NE agregado, cada uma das duas mudanças na receita de produção — **(K)** o LightGBM quantílico prever o índice de céu claro da geração, `k = y / (scale × c)`, com `c = max(clearsky_ghi, g0) / 1000`, e a previsão voltar a MW multiplicada pelo mesmo `scale × c`; **(Mo)** a restrição monotônica crescente (+1) do LightGBM nas colunas de radiação de onda curta dos três NWPs —, e as duas juntas **(KMo)**, reduzem o CRPS completo contra a produção, com o conformal de produção por cima, e o ganho vem da informação física que cada mudança põe (o céu claro do próprio dia; o sinal da radiação), não de uma reponderação ou de uma restrição quaisquer (placebos abaixo).

### Série

Célula decisiva única: `ne_sol`. Emissão em D 13:00 BRT, alvo D+1 00 a 23 h, UTC−3 (Fortaleza). A família de Holm deste estudo é a dos três braços contra P (**m = 3**: K, Mo, KMo). Sem série de controle (a eólica não tem céu claro; as usinas não entram).

### A receita (fixada aqui; mudar qualquer item é outro nome e outro registro)

1. **O quadro.** O quadro de produção da solar (`operational_d1._multi_frames` com GFS + IFS + ICON, como em `recency_weights.ne_world("sol")`): as mesmas linhas e as mesmas 60 features para todos os braços, inclusive as lacunas de NWP já retiradas por `drop_nwp_gaps`. Os caches de NWP são lidos como estão (`NEML_NWP_OFFLINE=1`) e toda conexão de rede é recusada (`standard_metrics._forbid_network`).
2. **O modelo.** `models.d1.D1QuantileModel` com `_PARAMS` sem ajuste, treino como `operational_d1.walk_forward` (refit mensal desde 2024-10; treino: `issue_date` ≥ `NWP_TRAIN_START` e `target_time` ≤ `obs_cutoff(m)`; `assert_nwp_complete`). As features entram como na produção (as colunas de geração divididas por `scale`, `models.d1._design`), em todos os braços.
3. **O fator de céu claro (K).** Por linha, `c = max(clearsky_ghi, g0) / 1000`, com `clearsky_ghi` a coluna do quadro (a mesma função de céu claro da produção, Haurwitz, média dos sítios `TECH_SITES["sol"]` no meio da hora; nenhum outro modelo de céu claro) e **g0 = 50 W/m²** (fixado aqui, não escolhido com dados: o Haurwitz dá cerca de 50 W/m² com o Sol a 5° de altura, zênite 85°, o corte usual abaixo do qual o índice de céu claro é instável). O alvo do LightGBM é `(y / c) / scale` (o `D1QuantileModel` ajustado com `y / c` no lugar de `y`), e cada quantil cru volta a MW como `q_MW = c × q`, depois de o modelo já o ter ordenado, multiplicado por `scale` e recortado em 0 (`predict` de produção). Como `c > 0`, a ordem e o recorte em 0 são preservados.
4. **A noite e a aurora.** Sem regra própria: nas horas com `clearsky_ghi` < g0 (inclusive a noite, `clearsky_ghi` = 0) o fator fica em `g0 / 1000 = 0,05`, o alvo é `y / (0,05 × scale)` e o modelo aprende os zeros da noite como a produção aprende. Declarado: a perda de pinball sobre `k` pesa cada linha por `1 / c` em relação à perda sobre `y / scale` (até 20× nas horas de aurora e crepúsculo contra o meio-dia); isso é parte do braço K, não um defeito.
5. **A restrição (Mo).** `monotone_constraints` = +1 nas 18 colunas `nwp_*shortwave_radiation*` (as colunas `shortwave_radiation` e `shortwave_radiation_next` de GFS, IFS e ICON nos três sítios), 0 nas outras 42; `monotone_constraints_method = "advanced"` (o método que impõe a restrição de forma exata com menos sobre-restrição que `basic` e `intermediate`; fixado aqui), `monotone_penalty = 0` (padrão). O código confere, antes de treinar, que são exatamente 18 colunas e que todas são de onda curta.
6. **A entrega.** Sobre os quantis crus em MW de cada braço, o pós-processamento de produção, como em `recency_weights.deliver_ne`: o calibrador de produção (`CALIBRATOR["sol"]`) sobre os resíduos do **próprio braço** (`evaluation.probabilistic.dense_walk_forward`, grade alinhada de 99 níveis), e mediana, intervalo e grade recortados a [0, capacidade SIGA do dia de emissão]. O conformal é em MW, como na produção. Cada braço tem a sua própria caminhada do conformal (aquecimento a partir de 2024-10-01).
7. **Parâmetros livres escolhidos com dados: 0** em todos os braços (g0, o método da restrição e as colunas estão fixados aqui).

### Braços

Todos sobre as mesmas linhas (dia de emissão em 2025-01-01..2026-10-12, `y`, q50 e grade densa finitos em todos; `clearsky_ghi` > 0).

- **P** = produção recalculada pelo mesmo código, que tem de reproduzir o cache de produção **bit a bit** (q0.1, q0.5 e q0.9 crus contra `operational_d1_preds_sol_b_mnwp.parquet`, |Δ| máx. **0**, nenhuma linha faltante; senão é defeito do estudo e o resultado não é lido).
- **K** = P com o alvo de índice de céu claro (receita, itens 3 e 4).
- **Mo** = P com a restrição monotônica (item 5).
- **KMo** = os dois.
- **Kp** (placebo de K) = K com o fator `c′` de **outro dia do mesmo mês, na mesma hora**: para a linha com alvo no dia d de um mês de n dias, `c′ = max(clearsky_ghi(t′), g0) / 1000` com `t′` a mesma hora do dia `d′ = ((d − 1 + ⌊n / 2⌋) mod n) + 1` do mesmo mês (meio mês adiante, circular dentro do mês), calculado pela mesma função `data.operational.clearsky_ghi` nos mesmos sítios. O mesmo `c′` divide o alvo e multiplica a previsão. O céu claro é astronômico: usar um dia posterior não vaza informação. Kp guarda o envelope diário e sazonal do fator e a reponderação `1 / c`, e quebra só a correspondência com o dia certo; a diferença está sobretudo nas horas de aurora e crepúsculo (no NE o nascer do Sol anda alguns minutos, até cerca de 10, em meio mês). Declarado: K contra Kp testa a informação do céu claro do próprio dia, não o envelope; se o ganho de K vier só do envelope e da reponderação, o item 2 falha por construção.
- **Mop** (placebo de Mo) = P com +1 no mesmo número de colunas (18), as de `temperature_2m` e `wind_speed_100m` dos três NWPs nos três sítios, com o mesmo método: restrições sem sinal físico definido na geração solar (a temperatura acompanha o sol, mas reduz a eficiência; o vento resfria os módulos). A nebulosidade fica de fora porque +1 nela é antifísico e faria do placebo um espantalho. Mo contra Mop separa o sinal físico da radiação de uma regularização genérica por restrição.
- **KpMop** (placebo de KMo) = o fator de Kp e as restrições de Mop juntos.

### H95a: retrospectiva (desenvolvimento, sem veredito)

#### Janela e métricas

Dias de emissão **2025-01-01..2026-10-12**, walk-forward com refit mensal (nenhum ajuste vê o mês que pontua).

- **Primária:** ganho relativo do **CRPS completo** (99 níveis, grade alinhada) de X ∈ {K, Mo, KMo} contra P, `1 − CRPS_X / CRPS_P`, IC de bloco móvel de 7 dias (1000 sorteios, semente 0, `algo_gate.block_skill_ci`), Holm com m = 3 na forma de intervalos: os três braços testados a **98,33 %**; os que passam saem, os restantes são testados a 97,5 % (se um passou) e depois a 95 % (se dois passaram); para quando nenhum novo passa.
- **Secundárias:** ganho do RMSE da mediana da grade (IC 95 %, `models.d1.block_bootstrap_skill`); cobertura do intervalo de 80 % entregue; largura; P(y ≤ q50); PIT de 10 classes (desvio máximo para 0,10); por ano; X contra o seu placebo (K–Kp, Mo–Mop, KMo–KpMop; CRPS, IC 98,33 %).
- **Descritivas (não decidem):** K contra Kp e Mop contra P, Kp contra P, KMo contra K e contra Mo (interação); o ganho de CRPS de X contra P por faixa de céu claro (`clearsky_ghi` < 200, 200 a 600 e ≥ 600 W/m²).
- **Definição padrão (descritiva, reusa `scripts/experiments/standard_metrics.py`):** NMAE e NRMSE em % da capacidade no momento (`standard_metrics.siga_capacity`) da mediana da grade de P, K, Mo e KMo e do ONS `val_previsao` e `val_programado` (`standard_metrics.ne_ons`), nas linhas pontuadas em que o ONS existe, em todas as horas pontuadas, com corte e sem corte (`standard_metrics.cut_state`, corte > 1 % da capacidade), com IC 95 % de bloco de 7 dias e as diferenças X − P e X − `val_previsao` (`standard_metrics.score`).

#### Portão G95 (vira candidato a sombra?)

Calculado por `scripts/experiments/ne_solar_kt.py --stage describe`, a criar depois do commit deste registro. Vale para o braço X ∈ {K, Mo, KMo} se, ao mesmo tempo:

1. **CRPS completo contra a produção:** ganho de X contra P com limite inferior do IC > 0, no nível de Holm do braço (acima);
2. **Placebo:** ganho de CRPS de X contra o seu placebo (K–Kp, Mo–Mop, KMo–KpMop) com limite inferior do IC de 98,33 % > 0;
3. **Item 6:** estimativa pontual do ganho de CRPS de X contra P em 2026-01-01..2026-10-12 ≥ 0;
4. **RMSE da mediana:** ganho pontual de X contra P ≥ 0;
5. **Calibração:** cobertura do intervalo de 80 % entregue de X em **0,80 ± 0,02**;
6. **PIT:** desvio máximo do PIT de 10 classes de X ≤ o de P + 0,01;
7. **Igualdade:** P reproduz o cache de produção (|Δ| máx. 0, sem linha faltante).

Não há ganho mínimo além do IC > 0. Se G95 vale em X, X é **candidato a sombra** (rótulo máximo; nada é declarado por este estudo). Se valer em mais de um braço, o relato lista todos e não escolhe; a escolha (e o confronto com a combinação por NWP da H91, candidata na mesma série) cabe ao Tier 1. Se não vale, o braço fica **descritivo**. O resultado é gravado na seção "Resultado" por commit, antes de qualquer declaração.

### Vazamento e correção: testes exigidos antes de qualquer número

Todos vistos primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_ne_solar_kt.py`:

1. **Envenenamento do futuro.** Num quadro sintético, mudar o `y` e todas as features das linhas com `target_time` > `obs_cutoff(m)` e das linhas de dias de emissão posteriores ao mês m não muda as previsões do mês m de P, K, Mo, KMo nem Kp (tolerância zero). Controle vermelho: um walk-forward sem o filtro `target_time ≤ corte` é apanhado.
2. **Oráculo da transformação do alvo (ida e volta, valores à mão).** Para `clearsky_ghi` = (0, 30, 50, 800, 1000) W/m² e g0 = 50: `c` = (0,05; 0,05; 0,05; 0,8; 1,0) (literais no teste); com `scale` = 1000 e `y` = (0, 3, 10, 400, 900), o alvo é (0; 0,06; 0,2; 0,5; 0,9), e a volta dá `y` de novo; num caso com fatores potências de 2 a ida e volta é exata bit a bit. Num mundo sintético em que `y = 0,7 × scale × c` em todas as linhas, K devolve `y` (o alvo é constante); sem a multiplicação de volta, o teste falha.
3. **O placebo Kp.** O dia `d′` de casos à mão (dia 1 de um mês de 31 dias → dia 16; dia 20 → dia 4; dia 15 de fevereiro de 28 dias → dia 1), sempre no mesmo mês e na mesma hora, e o fator de Kp difere do de K.
4. **A restrição.** As 18 colunas de onda curta (e só elas) recebem +1 no vetor de Mo, e as 18 de temperatura e vento no de Mop; num quadro sintético com relação não monotônica, a previsão de Mo não diminui quando uma coluna restrita cresce, e a de P sem restrição diminui (controle vermelho).
5. **Holm na forma de intervalos.** Casos à mão: um braço que só passa a 97,5 % entra se outro passou a 98,33 %, e não entra se nenhum passou.

### Família de Holm da promoção (política do ledger, item 6)

A incumbente equivalente é a produção da solar do NE. X só entra na família de promoção se vencer P no recorte 2026-01-01..2026-10-12 com IC 95 % de bloco de 7 dias > 0 em CRPS completo **e** em RMSE da mediana (o recorte é desenvolvimento já visto por outros diagnósticos, declarado). Entrando, m = 11 passa a 11 + (nº de células que entram); sem isso, X fica descritivo e m não muda. Este estudo só relata; quem declara é o Tier 1.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12 (inclusive o G95); os placebos, as interações, as faixas de céu claro e a definição padrão (descrevem, não decidem); qualquer variante derivada depois de ver resultado (outro g0, outro modelo de céu claro (Ineichen, REST2, McClear), céu claro por usina, outro método ou outras colunas da restrição, nebulosidade com −1, alvo de céu claro com o conformal no espaço do índice, hiperparâmetros próprios, a combinação com os modelos por NWP da H91): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda `src/`, `config/`, os workflows, o site, `forecast_daily`, a receita ou o calibrador de produção, nem nenhum artefato de `data/operational/`. Os braços vivem só no script do estudo. Não declara sombra e não aparece no site, nos endpoints nem em produto nenhum. Não lê o Open-Meteo pela rede.

### Fora do escopo

A eólica do NE e as usinas; outros modelos de céu claro; o IFS ENS (H87); a combinação por NWP (H91) com K ou Mo; restrições na eólica; a semana e a manhã.

### Leituras que o registro deixa ao código

- O nome dos arquivos de saída (`data/processed/ne_solar_kt/`) e do `gate.json`.
- A forma exata do relato da definição padrão e das faixas de céu claro.

### Como rodar (a criar depois do commit deste registro)

```
NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 .venv/bin/python scripts/experiments/ne_solar_kt.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/ne_solar_kt.py --stage describe` em 2026-10-24. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se um braço vira candidato a sombra (portão G95), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do pré-registro (`tests/experiments/test_ne_solar_kt.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número. Caches de NWP lidos como estão (`NEML_NWP_OFFLINE=1`) e toda conexão de rede recusada.

### Verificações

- 7738 horas pontuadas (`clearsky_ghi` > 0) em 646 dias de emissão; 60 features em todos os braços.
- P contra o cache de produção: 17622 linhas, 0 faltantes, max |Δ| = 0.00e+00.
- `clearsky_ghi` do quadro igual à função de produção (`data.operational.clearsky_ghi`, sítios `TECH_SITES["sol"]`) em todas as linhas; Kp usa a mesma função.
- Mo, KMo, Mop e KpMop não rodam (o LightGBM recusa `monotone_constraints` no objetivo quantílico; seção "Desvio do pré-registro"); Holm com m = 3, K testado a 98,33 %.
- Linhas do quadro com `clearsky_ghi` < g0 (fator no piso de 0,05): 0,529.
- Proveniência: código `48ee9012ba06` (script sem alteração local: vale), lightgbm 4.7.0, pandas 3.0.6, numpy 2.5.4, pvlib 0.16.1, g0 = 50 W/m², `OMP_NUM_THREADS` = 3.
- Carga média (1, 5, 15 min) no início 11.8, 8.0, 5.6 e no fim 12.5, 9.1, 6.3.

### Braços (CRPS completo em MW; RMSE da mediana da grade em MW; cobertura do intervalo entregue)

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|---|
| P | 495.0 | 937.6 | 0,487 | 0,800 | 0,800 | 2244 | 0,0077 |
| K | 517.9 | 986.8 | 0,502 | 0,796 | 0,796 | 2345 | 0,0091 |
| Kp | 532.0 | 1009.2 | 0,494 | 0,800 | 0,800 | 2423 | 0,0042 |

### Ganhos de CRPS completo (IC de bloco de 7 dias a 98,33 %, 97,5 % e 95 %) e de RMSE da mediana (IC 95 %)

| comparação | CRPS (98,33 %) | CRPS (97,5 %) | CRPS (95 %) | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2025 | RMSE 2026 |
|---|---|---|---|---|---|---|---|---|
| K vs P | -4,62 % [-6,59; -2,67] | -4,62 % [-6,47; -2,72] | -4,62 % [-6,23; -2,91] | -5,41 % | -3,65 % | -5,24 % [-6,79; -3,47] | -5,60 % | -4,86 % |
| K vs Kp | +2,66 % [+0,60; +4,80] | +2,66 % [+0,75; +4,70] | +2,66 % [+0,98; +4,38] | +2,13 % | +3,31 % | +2,22 % [+0,53; +4,09] | +2,01 % | +2,45 % |
| Kp vs P | -7,47 % [-10,30; -4,52] | -7,47 % [-10,16; -4,72] | -7,47 % [-9,81; -5,04] | -7,70 % | -7,19 % | -7,64 % [-10,11; -5,22] | -7,77 % | -7,50 % |

### Ganho de CRPS contra P por faixa de céu claro (descritivo, IC 95 %)

| braço | `clearsky_ghi` < 200 (1324 h) | `clearsky_ghi` 200 a 600 (2100 h) | `clearsky_ghi` ≥ 600 (4314 h) |
|---|---|---|---|
| K | +3,68 % [-1,19; +7,83] | -5,65 % [-8,21; -2,90] | -4,93 % [-6,79; -2,81] |

### Portão G95

| item | K |
|---|---|
| 1 CRPS contra P, IC > 0 (Holm m = 3) | não vale |
| 2 contra o placebo, IC 98,33 % > 0 | vale |
| 3 item 6: ganho em 2026 ≥ 0 | não vale |
| 4 RMSE da mediana ≥ 0 | não vale |
| 5 cobertura 0,80 ± 0,02 | vale |
| 6 PIT ≤ o de P + 0,01 | vale |
| 7 P bit a bit com o cache | vale |

- K contra P: CRPS -4,62 % [-6,59; -2,67] (IC 98,33 %), -4,62 % [-6,23; -2,91] (IC 95 %), nível de Holm em que passou: nenhum; contra Kp +2,66 % [+0,60; +4,80]; **G95 não vale**.

**Resultado de G95:** **não vale**: K fica **descritivo**, nada é emitido nem declarado.

<!-- G95 {"K": false} -->

### Família de Holm da promoção (relato)

Recorte 2026-01-01..2026-10-12, IC 95 % de bloco de 7 dias, X contra P (a entrada pede G95 e os dois limites inferiores, de CRPS completo e de RMSE da mediana, > 0):

- K: CRPS -3,65 % [-5,93; -1,28], RMSE -4,86 % [-7,17; -2,05] → não entra na família.

### Definição padrão (descritiva): NMAE e NRMSE em % da capacidade no momento, contra o ONS

Mediana da grade de cada braço, horas pontuadas em que o ONS existe (`clearsky_ghi` > 0), capacidade ANEEL SIGA do dia-alvo, corte > 1 % da capacidade (`standard_metrics`), IC 95 % de bloco de 7 dias.

| horas | dias | métrica | P | K | Kp | ONS prev | ONS prog | K − P | K − prev | P − prev |
|---|---|---|---|---|---|---|---|---|---|---|
| todas | 644 | NMAE | 6,71 [6,41; 7,05] | 7,09 [6,77; 7,42] | 7,29 [6,96; 7,61] | 12,67 [11,72; 13,63] | 5,96 [5,70; 6,30] | +0,38 [+0,25; +0,52] | -5,58 [-6,59; -4,60] | -5,96 [-6,98; -4,96] |
| todas | 644 | NRMSE | 9,03 [8,58; 9,52] | 9,51 [9,02; 9,99] | 9,69 [9,21; 10,14] | 18,22 [16,99; 19,38] | 8,07 [7,68; 8,54] | +0,48 [+0,32; +0,62] | -8,71 [-9,87; -7,53] | -9,19 [-10,37; -7,93] |
| com corte | 618 | NMAE | 7,62 [7,23; 8,04] | 8,06 [7,65; 8,48] | 8,25 [7,84; 8,65] | 16,17 [15,10; 17,21] | 6,73 [6,38; 7,19] | +0,43 [+0,29; +0,56] | -8,11 [-9,12; -7,07] | -8,54 [-9,60; -7,46] |
| com corte | 618 | NRMSE | 9,88 [9,34; 10,47] | 10,41 [9,85; 10,97] | 10,58 [10,03; 11,15] | 21,28 [20,04; 22,39] | 8,86 [8,35; 9,45] | +0,53 [+0,35; +0,67] | -10,87 [-11,96; -9,67] | -11,40 [-12,54; -10,15] |
| sem corte | 626 | NMAE | 4,45 [3,99; 4,83] | 4,69 [4,18; 5,20] | 4,89 [4,36; 5,37] | 3,95 [3,65; 4,26] | 4,02 [3,70; 4,35] | +0,25 [+0,02; +0,51] | +0,74 [+0,37; +1,09] | +0,50 [+0,22; +0,73] |
| sem corte | 626 | NRMSE | 6,43 [5,89; 6,85] | 6,75 [6,08; 7,32] | 6,98 [6,29; 7,54] | 5,52 [5,15; 5,90] | 5,64 [5,24; 6,05] | +0,32 [+0,00; +0,66] | +1,23 [+0,69; +1,68] | +0,91 [+0,50; +1,25] |

### Reprodução

Duas execuções seguidas (`--stage describe`, 2026-10-24 13:45 e 13:47 BRT) dão `gate.json` idêntico em todas as métricas (só a carga média muda). O P reproduz os números de P da H84 e da H91 (CRPS 495,0 MW, RMSE 937,6 MW) e os da H89 na definição padrão (NMAE sem corte 4,45 %; ONS 3,95 %). Os avisos de falta dos arquivos de corte solar de 2024-02 e 2024-03 não tocam a janela pontuada. Máquina compartilhada com a produção e outras frentes (carga até 13 no fim da segunda execução), `nice -n 15`, 3 threads; não é benchmark.

### Leitura (descritiva, não é veredito)

1. **K perde de P.** CRPS completo −4,62 % [−6,59; −2,67] (IC 98,33 %), RMSE da mediana −5,24 % [−6,79; −3,47], os dois anos negativos (2025 −5,41 %, 2026 −3,65 %): falham os itens 1, 3 e 4. A cobertura (0,796) e o PIT (0,0091) ficam dentro do portão. K é **descritivo**; nada declarado.
2. **Onde perde.** Por faixa de céu claro, K perde nas horas de sol forte (200 a 600 W/m² −5,65 % [−8,21; −2,90]; ≥ 600 W/m² −4,93 % [−6,79; −2,81]), onde está quase toda a energia, e ganha um pouco, sem IC > 0, nas de sol baixo (< 200 W/m² +3,68 % [−1,19; +7,83]). É o que a reponderação declarada no registro (item 4 da receita: a perda sobre `k` pesa cada linha por `1 / c`, até 20× na aurora) faria: o ajuste gasta árvores nas bordas do dia. Esta explicação não foi testada.
3. **O céu claro do próprio dia informa, mas não basta.** K vence o placebo Kp (+2,66 % [+0,60; +4,80], item 2 vale): o fator com o dia certo é melhor que o de meio mês adiante. Os dois perdem de P (Kp −7,47 %); a produção, com `clearsky_ghi` como feature e o alvo `y / scale`, já aproveita o céu claro melhor que a normalização do alvo.
4. **A distância até o ONS cresce.** Sem corte: NMAE K 4,69 %, P 4,45 %, ONS `val_previsao` 3,95 % (K − P +0,25 pp [+0,02; +0,51]). Com corte, K também piora (+0,43 pp).
5. **Mo, KMo e os placebos de restrição ficaram sem teste.** O LightGBM 4.7.0 não aceita `monotone_constraints` no objetivo quantílico (seção "Desvio do pré-registro"). Testar a restrição física pede outra receita (outro objetivo ou biblioteca), que é outra hipótese e cabe ao Tier 1.

## Desvio do pré-registro

Registrado em 2026-10-24, depois do commit do pré-registro (e50b14c) e **antes** de qualquer número: nenhum braço foi ajustado em dado real quando o desvio apareceu. Ele veio do primeiro teste sintético da restrição, não de dado.

1. **Mo, KMo, Mop e KpMop não podem ser executados na receita registrada.** O LightGBM 4.7.0 (o da `.venv` de produção) recusa `monotone_constraints` com o objetivo quantílico, com qualquer método (`basic`, `intermediate`, `advanced`): `LightGBMError: Cannot use monotone_constraints in quantile objective, please disable it` (o mesmo vale para `regression_l1`; só o objetivo L2 aceita). A causa é a renovação da saída das folhas pelo quantil dos resíduos (`RenewTreeOutput`), que não respeita a restrição. O teste `test_lightgbm_refuses_monotone_constraints_in_the_quantile_objective` fixa isso: se uma versão futura aceitar, ele fica vermelho e Mo volta a ser testável.
2. **O que muda.** Só K, contra P e contra o placebo Kp, é calculado. O portão G95 vale só para K, com os mesmos sete itens (o item 2 é K contra Kp). A família de Holm **continua com m = 3**, de forma conservadora: Mo e KMo contam como braços que não passam, então K é testado só a **98,33 %** (o primeiro nível do Holm na forma de intervalos). Nenhum parâmetro, janela, braço restante ou regra de leitura muda.
3. **O que não se faz aqui.** Trocar Mo por outra forma de restrição (outro objetivo, outra biblioteca, rearranjo monotônico pós-ajuste, quantis por L2) seria uma hipótese nova, com escolha metodológica própria: fica para o Tier 1 decidir, com outro nome e outro registro.
