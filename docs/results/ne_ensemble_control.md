# Controle de conjunto para a média por NWP no NE (H94)

## Pré-registro

Escrito em 2026-10-24 **antes** de qualquer código de estudo e de qualquer número desta hipótese. Nenhum membro de subespaço aleatório nem de bagging foi ajustado no NE nesta receita, e nenhum CRPS, RMSE, cobertura, PIT, NMAE ou ganho dos braços S, S′, B e B8 definidos abaixo foi calculado. Os únicos números vistos são os já registrados em `ne_per_nwp.md` (H91) e `standard_metrics.md` (H89), citados abaixo. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo (`scripts/shadow.py scoreboard`), com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** (item 7), antes do código. Regra do sha256 do texto: da linha `## Pré-registro` até a linha anterior a `## Resultado` ou a `## Desvio do pré-registro` (a primeira que houver, ou o fim do arquivo), sem as quebras de linha finais (`algo_gate.prereg_sha`).

O estudo tem uma só parte, **H94a**, retrospectiva e de desenvolvimento. Ela responde a uma pergunta de atribuição sobre a H91 e decide só se um conjunto genérico vira candidato a sombra. Uma sombra prospectiva pediria o seu próprio pré-registro, por quem a declara (Tier 1).

### Origem da hipótese, e o que ela já viu

1. **A H91** (`ne_per_nwp.md`, commits fbe9683, 8e84f06 e 4727aec): no NE solar, C = média com pesos iguais dos quantis crus de P (produção conjunta) e de três LightGBMs de um NWP só (Mg GFS, Mi IFS, Mc ICON, cada um com as 15 features não-NWP de produção e as 15 colunas do seu NWP) ganha de P em CRPS completo +1,30 % [+0,52; +2,03] (IC 97,5 %), 2026 +2,24 %; na eólica, +0,10 % [−1,43; +1,41] (falha). Cada membro de um NWP perde de P (solar −1,6 a −1,9 %), os erros da mediana têm correlação 0,92 a 0,96, e o placebo Cp (colunas NWP de D − 7) é muito mais fraco que P.
2. **O limite declarado da H91** (leitura 3 do seu Resultado): o placebo exclui que o ganho venha de somar três modelos quaisquer, mas **não** separa a informação de cada NWP de um efeito genérico de conjunto: quatro modelos treinados em subconjuntos disjuntos das colunas NWP são também um subespaço aleatório (Ho 1998), e a média de quantis de membros com erros pouco correlacionados reduz o CRPS por si só.
3. **O que não foi visto:** nenhum conjunto de LightGBMs do mesmo tamanho sem partição por NWP (subespaço aleatório ou bagging) foi ajustado ou pontuado no NE.

### Hipótese

No NE solar, o ganho de CRPS completo de C (a média de quantis da H91) contra a produção vem da **partição das colunas NWP por modelo de NWP**, e não só da diversidade de um conjunto de quatro LightGBMs: C ganha, com IC > 0, de dois conjuntos de quatro membros (P incluído) do mesmo tamanho e com a mesma combinação, cujos três membros extras **não** são separados por NWP — S (subespaço aleatório: partição aleatória das mesmas colunas NWP) e B (bagging de linhas e colunas com sementes diferentes). Pergunta secundária: S e B, conjuntos genéricos, ganham de P na solar e na eólica?

### Séries

`ne_sol` e `ne_eol`. Emissão em D 13:00 BRT, alvo D+1 00 a 23 h, UTC−3 (Fortaleza). A pergunta de atribuição (C contra S e B) é decisiva só na solar, onde a H91 achou o ganho; na eólica ela é descritiva. Sem série de controle (as usinas não entram).

### A receita (fixada aqui; mudar qualquer item é outro nome e outro registro)

1. **O quadro.** O quadro de produção da série (`recency_weights.ne_world`, `operational_d1._multi_frames` com GFS + IFS + ICON), as mesmas linhas para todos os braços, como na H91. Caches de NWP lidos como estão (`NEML_NWP_OFFLINE=1`) e toda conexão de rede recusada (`standard_metrics._forbid_network`).
2. **Os modelos.** `models.d1.D1QuantileModel`, treino como `operational_d1.walk_forward` (refit mensal desde 2024-10; treino: `issue_date` ≥ `NWP_TRAIN_START` e `target_time` ≤ `obs_cutoff(m)`). P, Mg, Mi, Mc e os membros de S e S′ usam `_PARAMS` sem mudança e o próprio `operational_d1.walk_forward`. Os membros de bagging usam `_PARAMS` com quatro chaves trocadas (abaixo), num laço de walk-forward que repete o de produção (mesmo corte, mesmos meses, mesmo `assert_nwp_complete`); com os `_PARAMS` intactos esse laço tem de dar o mesmo que `walk_forward`, bit a bit (teste).
3. **Os membros.** Seja `N` a lista das colunas `nwp_*` de P (45: 5 variáveis × 3 sítios × 3 NWPs) e `base` as 15 não-NWP (`BASE_FEATURES`), na ordem de P.
   - **Mg, Mi, Mc** (da H91): `base` + as 15 colunas de um NWP.
   - **S1, S2, S3** (subespaço aleatório, semente **94**): `perm = numpy.random.default_rng(94).permutation(sorted(N))`; o membro Sk recebe `base` + as colunas de `perm[15(k−1) : 15k]`, na ordem de P. É uma partição aleatória das mesmas 45 colunas em três blocos de 15, disjuntos e com união `N`, o tamanho exato dos blocos da H91; o que muda é só o agrupamento (não por NWP).
   - **S′1, S′2, S′3** (descritivo): a mesma receita com a semente **95** (uma segunda partição, para medir quanto o resultado depende do sorteio).
   - **Bk** (bagging, k = 1..7): todas as features de P e `_PARAMS` com `subsample` (bagging_fraction) = **0,8**, `subsample_freq` = **1**, `colsample_bytree` (feature_fraction) = **0,5** e `random_state` = **k**. A fração de colunas 0,5 iguala a fração que cada membro da H91 vê (30 de 60), aqui sorteada por árvore; a de linhas, 0,8, é o valor usual de bagging. Nenhum desses valores é escolhido com dados.
4. **A combinação.** Por linha e por nível k ∈ {0,1; 0,5; 0,9}, a média com pesos iguais dos quantis **crus** (antes do conformal) dos membros, em MW; depois os três valores da linha são **ordenados** (`ne_per_nwp.combine`).
5. **A entrega.** O pós-processamento de produção (`recency_weights.deliver_ne`): o calibrador de produção sobre os resíduos do **próprio braço** (grade de 99 níveis), mediana, intervalo e grade recortados a [0, capacidade SIGA do dia de emissão], cada braço com a sua caminhada do conformal (aquecimento desde 2024-10-01).
6. **Parâmetros livres escolhidos com dados: 0** em todos os braços.

### Braços

Todos sobre as mesmas linhas (dia de emissão em 2025-01-01..2026-10-12, `y`, q50 e grade densa finitos em todos; solar com `clearsky_ghi` > 0), quatro membros com pesos 1/4 salvo B8:

- **P** = produção recalculada (`operational_d1.walk_forward`), que reproduz o cache de produção **bit a bit** (q0.1, q0.5 e q0.9 crus contra `operational_d1_preds_{eol,sol}_b_mnwp.parquet`, |Δ| máx. 0, nenhuma linha faltante).
- **C** = P + Mg + Mi + Mc (a da H91), que tem de reproduzir **bit a bit** os quantis crus de Mg, Mi, Mc e C gravados pela H91 (`data/processed/ne_per_nwp/raw_ne_{sol,eol}_{Mg,Mi,Mc,C}.parquet` do ramo da H91, copiados com sha256 conferido para `data/processed/ne_ensemble_control/h91/`; |Δ| máx. 0, nenhuma linha faltante); o CRPS completo entregue de C tem de ser o do `gate.json` da H91 (tolerância 1e-9 relativa).
- **S** = P + S1 + S2 + S3 (controle de subespaço aleatório).
- **B** = P + B1 + B2 + B3 (controle de bagging).
- **S′** (descritivo) = P + S′1 + S′2 + S′3.
- **B8** (descritivo) = P + B1..B7, pesos 1/8 (mais membros ajudam?).
- Os membros sozinhos (Mg, Mi, Mc, S1..S3, B1..B3), entregues com o calibrador, são descritivos.

S e B são os controles (placebos) da pergunta de atribuição: mesmo número de membros, mesmo P, mesma combinação e mesma entrega que C; só a forma de diversificar os três membros extras muda. Não há outro placebo; o Cp da H91 já excluiu membros sem informação do dia.

### H94a: retrospectiva (desenvolvimento, sem veredito)

#### Janela e métricas

Dias de emissão **2025-01-01..2026-10-12**, walk-forward com refit mensal (nenhum ajuste vê o mês que pontua).

- **Primária:** ganho relativo do **CRPS completo** (99 níveis, grade alinhada) `1 − CRPS_a / CRPS_b`, IC de bloco móvel de 7 dias (1000 sorteios, semente 0, `algo_gate.block_skill_ci`), nos níveis do Holm abaixo; o IC de 95 % é reportado ao lado.
- **Família F94 (m = 6, Holm na forma de intervalos, α = 0,05):**
  - F1: C contra S, `ne_sol`;
  - F2: C contra B, `ne_sol`;
  - F3: S contra P, `ne_sol`;
  - F4: B contra P, `ne_sol`;
  - F5: S contra P, `ne_eol`;
  - F6: B contra P, `ne_eol`.
  Passo j (j hipóteses já rejeitadas): toda hipótese restante cujo limite inferior do IC de nível 1 − 0,05 / (6 − j) seja > 0 é rejeitada; repete-se até nenhuma nova rejeição.
- **Secundárias:** ganho do RMSE da mediana da grade (IC 95 %, `models.d1.block_bootstrap_skill`); cobertura do intervalo de 80 % entregue; largura; P(y ≤ q50); PIT de 10 classes; por ano.
- **Descritivas (não decidem):** C contra P (reprodução da H91), C contra S e B na eólica, S′ contra P e contra S, B8 contra P, contra B e contra C, os membros sozinhos contra P, e a correlação dos erros da mediana crua entre os membros de cada conjunto (média dos pares extra–extra e P–extra).
- **Definição padrão (descritiva, `scripts/experiments/standard_metrics.py`):** NMAE e NRMSE em % da capacidade no momento (`standard_metrics.siga_capacity`) da mediana da grade de P, C, S, B, S′ e B8 e do ONS `val_previsao` e `val_programado` (`standard_metrics.ne_ons`), nas linhas pontuadas em que o ONS existe, em todas as horas, com corte e sem corte (`standard_metrics.cut_state`, corte > 1 % da capacidade), IC 95 % de bloco de 7 dias, e as diferenças C − P, S − P, B − P, C − S, C − B e P − `val_previsao` (`standard_metrics.score`).
- **Custo:** tempo de parede de cada walk-forward e por ajuste mensal, carga média (`os.getloadavg`) no início e no fim; máquina compartilhada, `nice -n 15`, 3 threads; ordem de grandeza, não benchmark.

#### Leitura de atribuição (NE solar; fixada aqui)

- **"Informação por NWP"** se, ao mesmo tempo: F1 e F2 rejeitadas na família F94; estimativa pontual de C contra S **e** de C contra B em 2026-01-01..2026-10-12 ≥ 0 (item 6); e as duas reproduções (P e C) valem.
- Senão, **"não se distingue de conjunto"** se F3 ou F4 for rejeitada com estimativa pontual em 2026 ≥ 0: um conjunto genérico do mesmo tamanho já ganha de P, e C não ganha dele com IC > 0.
- Senão, **"inconclusivo"**.
- Se alguma reprodução falhar, é defeito do estudo e a leitura não é feita.

#### Portão G94 (S ou B vira candidato a sombra?)

Calculado por `scripts/experiments/ne_ensemble_control.py --stage describe`, a criar depois do commit deste registro. Vale para o braço a ∈ {S, B} na série s se, ao mesmo tempo:

1. **CRPS contra a produção:** a hipótese "a contra P" de s (F3 a F6) rejeitada na família F94;
2. **Item 6:** estimativa pontual do ganho de CRPS de a contra P em 2026-01-01..2026-10-12 ≥ 0;
3. **RMSE da mediana:** ganho pontual de a contra P ≥ 0;
4. **Calibração:** cobertura do intervalo de 80 % entregue de a em **0,80 ± 0,02**;
5. **Igualdade:** P reproduz o cache de produção da série.

Se G94 vale, o braço é **candidato a sombra** em s (rótulo máximo; nada é declarado por este estudo). Se não, fica **descritivo**. A candidatura de C na solar (H91) não muda por este estudo; a leitura de atribuição é insumo para o Tier 1.

### Vazamento: testes exigidos antes de qualquer número

Todos vistos primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_ne_ensemble_control.py`:

1. **Envenenamento do futuro.** Num quadro sintético, mudar o `y` das linhas com `target_time` > `obs_cutoff(m)` e todas as features das linhas de dias de emissão posteriores ao mês m não muda as previsões do mês m de um membro de subespaço, de um membro de bagging nem da combinação (tolerância zero). Controle vermelho: um walk-forward sem o filtro `target_time ≤ corte` é apanhado.
2. **O laço de bagging é o de produção.** Com os `_PARAMS` intactos, o laço com parâmetros dá o mesmo que `operational_d1.walk_forward`, bit a bit; com os parâmetros de bagging, dá outra previsão, igual a si mesma com a mesma semente e diferente com outra semente.
3. **Partição aleatória.** Para a semente fixa: três blocos de 15, disjuntos, união = `N`, cada membro = `base` + o bloco na ordem de P, o mesmo resultado em duas chamadas, e nenhum bloco igual às colunas de um NWP.
4. **Oráculo do Holm.** Casos feitos à mão (limites inferiores literais por nível) com a sequência de rejeições conhecida, inclusive uma rejeição que só acontece no segundo passo.
5. **Oráculo da média de oito membros.** Valor calculado à mão (literal no teste).

### Família de Holm da promoção (política do ledger, item 6)

S ou B só entra na família de promoção se G94 valer e se vencer P no recorte 2026-01-01..2026-10-12 com IC 95 % de bloco de 7 dias > 0 em CRPS completo **e** em RMSE da mediana. Entrando, m = 11 passa a 11 + (nº de células que entram); sem isso, fica descritivo e m não muda. Este estudo só relata; quem declara é o Tier 1.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12 (inclusive a leitura de atribuição e o G94); S′, B8, os membros sozinhos, a eólica na pergunta de atribuição, os recortes por ano e por corte e a definição padrão (descrevem, não decidem); qualquer variante derivada depois de ver resultado (outras frações de bagging, outras sementes, mais membros como braço primário, outra partição, pesos aprendidos, subespaço com sobreposição): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda `src/`, `config/`, os workflows, o site, `forecast_daily`, a receita ou o calibrador de produção, nem nenhum artefato de `data/operational/`. Os membros de conjunto vivem só no script do estudo. Não declara sombra e não aparece no site, nos endpoints nem em produto nenhum. Não lê o Open-Meteo pela rede.

### Fora do escopo

As usinas (Cacimbas, Malhadinha); o AIFS, o IFS de 9 km e o IFS ENS; pesos online e empilhamento; hiperparâmetros próprios por membro além dos quatro do bagging; a semana e a manhã; a partição por variável física ou por sítio (seria outro registro).

### Leituras que o registro deixa ao código

- O nome dos arquivos de saída (`data/processed/ne_ensemble_control/`) e do `gate.json`.
- A forma exata das tabelas e do relato de custo.

### Como rodar (a criar depois do commit deste registro)

```
NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 <main>/.venv/bin/python scripts/experiments/ne_ensemble_control.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/ne_ensemble_control.py --stage describe` em 2026-10-24. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do pré-registro (`tests/experiments/test_ne_ensemble_control.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número. Caches de NWP lidos como estão (`NEML_NWP_OFFLINE=1`) e toda conexão de rede recusada.

### Verificações

- NE solar: 7738 horas pontuadas em 646 dias de emissão. P contra o cache de produção: 17622 linhas, 0 faltantes, max |Δ| = 0.00e+00. Contra os quantis crus gravados pela H91: P 17622 linhas, 0 faltantes, max |Δ| = 0.00e+00; Mg 17622 linhas, 0 faltantes, max |Δ| = 0.00e+00; Mi 17622 linhas, 0 faltantes, max |Δ| = 0.00e+00; Mc 17622 linhas, 0 faltantes, max |Δ| = 0.00e+00; C 17622 linhas, 0 faltantes, max |Δ| = 0.00e+00. CRPS entregue de C 488.5591 MW contra 488.5591 do `gate.json` da H91; reprodução **vale**.
- NE eólica: 15414 horas pontuadas em 646 dias de emissão. P contra o cache de produção: 17622 linhas, 0 faltantes, max |Δ| = 0.00e+00. Contra os quantis crus gravados pela H91: P 17622 linhas, 0 faltantes, max |Δ| = 0.00e+00; Mg 17622 linhas, 0 faltantes, max |Δ| = 0.00e+00; Mi 17622 linhas, 0 faltantes, max |Δ| = 0.00e+00; Mc 17622 linhas, 0 faltantes, max |Δ| = 0.00e+00; C 17622 linhas, 0 faltantes, max |Δ| = 0.00e+00. CRPS entregue de C 1120.5981 MW contra 1120.5981 do `gate.json` da H91; reprodução **vale**.

Partições sorteadas (colunas NWP de cada membro, sem o prefixo `nwp_`; as 15 não-NWP vão em todos):

- NE solar S1: `shortwave_radiation_juazeiro`, `temperature_2m_juazeiro`, `cloud_cover_caetite`, `ifs_shortwave_radiation_juazeiro`, `ifs_temperature_2m_juazeiro`, `ifs_shortwave_radiation_next_juazeiro`, `ifs_wind_speed_100m_petrolina`, `ifs_shortwave_radiation_next_petrolina`, `ifs_wind_speed_100m_caetite`, `ifs_temperature_2m_caetite`, `icon_wind_speed_100m_juazeiro`, `icon_temperature_2m_juazeiro`, `icon_shortwave_radiation_next_juazeiro`, `icon_shortwave_radiation_petrolina`, `icon_temperature_2m_caetite`
- NE solar S2: `wind_speed_100m_petrolina`, `temperature_2m_petrolina`, `temperature_2m_caetite`, `ifs_wind_speed_100m_juazeiro`, `ifs_cloud_cover_juazeiro`, `ifs_shortwave_radiation_petrolina`, `ifs_cloud_cover_petrolina`, `ifs_temperature_2m_petrolina`, `ifs_shortwave_radiation_caetite`, `ifs_shortwave_radiation_next_caetite`, `icon_shortwave_radiation_juazeiro`, `icon_cloud_cover_juazeiro`, `icon_shortwave_radiation_caetite`, `icon_wind_speed_100m_caetite`, `icon_cloud_cover_caetite`
- NE solar S3: `wind_speed_100m_juazeiro`, `cloud_cover_juazeiro`, `shortwave_radiation_next_juazeiro`, `shortwave_radiation_petrolina`, `cloud_cover_petrolina`, `shortwave_radiation_next_petrolina`, `shortwave_radiation_caetite`, `wind_speed_100m_caetite`, `shortwave_radiation_next_caetite`, `ifs_cloud_cover_caetite`, `icon_wind_speed_100m_petrolina`, `icon_cloud_cover_petrolina`, `icon_temperature_2m_petrolina`, `icon_shortwave_radiation_next_petrolina`, `icon_shortwave_radiation_next_caetite`
- NE solar S'1: `shortwave_radiation_juazeiro`, `temperature_2m_juazeiro`, `wind_speed_100m_petrolina`, `cloud_cover_petrolina`, `shortwave_radiation_caetite`, `wind_speed_100m_caetite`, `temperature_2m_caetite`, `ifs_shortwave_radiation_next_juazeiro`, `ifs_shortwave_radiation_petrolina`, `ifs_wind_speed_100m_caetite`, `ifs_shortwave_radiation_next_caetite`, `icon_shortwave_radiation_next_juazeiro`, `icon_wind_speed_100m_petrolina`, `icon_cloud_cover_caetite`, `icon_temperature_2m_caetite`
- NE solar S'2: `wind_speed_100m_juazeiro`, `shortwave_radiation_petrolina`, `temperature_2m_petrolina`, `cloud_cover_caetite`, `shortwave_radiation_next_caetite`, `ifs_shortwave_radiation_juazeiro`, `ifs_wind_speed_100m_petrolina`, `ifs_cloud_cover_petrolina`, `ifs_temperature_2m_petrolina`, `icon_wind_speed_100m_juazeiro`, `icon_cloud_cover_juazeiro`, `icon_temperature_2m_juazeiro`, `icon_shortwave_radiation_next_petrolina`, `icon_shortwave_radiation_caetite`, `icon_shortwave_radiation_next_caetite`
- NE solar S'3: `cloud_cover_juazeiro`, `shortwave_radiation_next_juazeiro`, `shortwave_radiation_next_petrolina`, `ifs_wind_speed_100m_juazeiro`, `ifs_cloud_cover_juazeiro`, `ifs_temperature_2m_juazeiro`, `ifs_shortwave_radiation_next_petrolina`, `ifs_shortwave_radiation_caetite`, `ifs_cloud_cover_caetite`, `ifs_temperature_2m_caetite`, `icon_shortwave_radiation_juazeiro`, `icon_shortwave_radiation_petrolina`, `icon_cloud_cover_petrolina`, `icon_temperature_2m_petrolina`, `icon_wind_speed_100m_caetite`
- NE eólica S1: `shortwave_radiation_fortaleza`, `temperature_2m_fortaleza`, `cloud_cover_caetite`, `ifs_shortwave_radiation_fortaleza`, `ifs_temperature_2m_fortaleza`, `ifs_shortwave_radiation_next_fortaleza`, `ifs_wind_speed_100m_mossoro`, `ifs_wind_speed_100m_caetite`, `ifs_temperature_2m_caetite`, `ifs_shortwave_radiation_next_caetite`, `icon_wind_speed_100m_fortaleza`, `icon_temperature_2m_fortaleza`, `icon_shortwave_radiation_next_mossoro`, `icon_temperature_2m_caetite`, `icon_shortwave_radiation_next_caetite`
- NE eólica S2: `wind_speed_100m_mossoro`, `temperature_2m_mossoro`, `temperature_2m_caetite`, `ifs_wind_speed_100m_fortaleza`, `ifs_cloud_cover_fortaleza`, `ifs_shortwave_radiation_mossoro`, `ifs_cloud_cover_mossoro`, `ifs_temperature_2m_mossoro`, `ifs_shortwave_radiation_next_mossoro`, `ifs_shortwave_radiation_caetite`, `icon_shortwave_radiation_fortaleza`, `icon_cloud_cover_fortaleza`, `icon_shortwave_radiation_caetite`, `icon_wind_speed_100m_caetite`, `icon_cloud_cover_caetite`
- NE eólica S3: `wind_speed_100m_fortaleza`, `cloud_cover_fortaleza`, `shortwave_radiation_next_fortaleza`, `shortwave_radiation_mossoro`, `cloud_cover_mossoro`, `shortwave_radiation_next_mossoro`, `shortwave_radiation_caetite`, `wind_speed_100m_caetite`, `shortwave_radiation_next_caetite`, `ifs_cloud_cover_caetite`, `icon_shortwave_radiation_next_fortaleza`, `icon_shortwave_radiation_mossoro`, `icon_wind_speed_100m_mossoro`, `icon_cloud_cover_mossoro`, `icon_temperature_2m_mossoro`
- NE eólica S'1: `shortwave_radiation_fortaleza`, `temperature_2m_fortaleza`, `wind_speed_100m_mossoro`, `cloud_cover_mossoro`, `shortwave_radiation_caetite`, `wind_speed_100m_caetite`, `temperature_2m_caetite`, `ifs_shortwave_radiation_mossoro`, `ifs_shortwave_radiation_next_mossoro`, `ifs_wind_speed_100m_caetite`, `ifs_shortwave_radiation_next_caetite`, `icon_wind_speed_100m_mossoro`, `icon_cloud_cover_caetite`, `icon_temperature_2m_caetite`, `icon_shortwave_radiation_next_caetite`
- NE eólica S'2: `wind_speed_100m_fortaleza`, `shortwave_radiation_mossoro`, `temperature_2m_mossoro`, `shortwave_radiation_next_mossoro`, `cloud_cover_caetite`, `ifs_shortwave_radiation_fortaleza`, `ifs_wind_speed_100m_mossoro`, `ifs_cloud_cover_mossoro`, `ifs_temperature_2m_mossoro`, `icon_wind_speed_100m_fortaleza`, `icon_cloud_cover_fortaleza`, `icon_temperature_2m_fortaleza`, `icon_shortwave_radiation_next_fortaleza`, `icon_shortwave_radiation_mossoro`, `icon_shortwave_radiation_caetite`
- NE eólica S'3: `cloud_cover_fortaleza`, `shortwave_radiation_next_fortaleza`, `shortwave_radiation_next_caetite`, `ifs_wind_speed_100m_fortaleza`, `ifs_cloud_cover_fortaleza`, `ifs_temperature_2m_fortaleza`, `ifs_shortwave_radiation_next_fortaleza`, `ifs_shortwave_radiation_caetite`, `ifs_cloud_cover_caetite`, `ifs_temperature_2m_caetite`, `icon_shortwave_radiation_fortaleza`, `icon_cloud_cover_mossoro`, `icon_temperature_2m_mossoro`, `icon_shortwave_radiation_next_mossoro`, `icon_wind_speed_100m_caetite`

### Braços (CRPS completo em MW; RMSE da mediana da grade em MW; cobertura do intervalo entregue)

**NE solar**

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|
| P | 495.0 | 937.6 | 0,487 | 0,800 | 2244 | 0,0077 |
| C | 488.6 | 926.9 | 0,491 | 0,799 | 2222 | 0,0076 |
| S | 490.4 | 929.4 | 0,495 | 0,800 | 2240 | 0,0066 |
| B | 492.4 | 930.0 | 0,478 | 0,799 | 2250 | 0,0102 |
| S' | 489.0 | 928.2 | 0,492 | 0,801 | 2230 | 0,0063 |
| B8 | 492.1 | 931.3 | 0,474 | 0,799 | 2257 | 0,0114 |
| Mg | 504.3 | 954.5 | 0,500 | 0,800 | 2307 | 0,0080 |
| Mi | 504.1 | 946.3 | 0,482 | 0,800 | 2302 | 0,0104 |
| Mc | 503.0 | 954.1 | 0,500 | 0,798 | 2304 | 0,0102 |
| S1 | 495.6 | 933.6 | 0,496 | 0,798 | 2279 | 0,0090 |
| S2 | 503.4 | 952.5 | 0,501 | 0,799 | 2290 | 0,0076 |
| S3 | 504.0 | 953.0 | 0,494 | 0,800 | 2311 | 0,0054 |
| B1 | 501.4 | 943.4 | 0,473 | 0,801 | 2325 | 0,0146 |
| B2 | 498.5 | 940.6 | 0,483 | 0,798 | 2280 | 0,0058 |
| B3 | 497.6 | 938.6 | 0,470 | 0,797 | 2289 | 0,0137 |

Correlação média dos erros da mediana crua (y − q0.5) entre os membros: C: extra–extra 0,927, P–extra 0,955; S: extra–extra 0,951, P–extra 0,967; B: extra–extra 0,978, P–extra 0,966; S': extra–extra 0,947, P–extra 0,966; B8: extra–extra 0,978, P–extra 0,965.

**NE eólica**

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|
| P | 1121.7 | 2106.9 | 0,614 | 0,803 | 5032 | 0,0380 |
| C | 1120.6 | 2101.7 | 0,622 | 0,803 | 5014 | 0,0427 |
| S | 1116.9 | 2095.3 | 0,620 | 0,802 | 4993 | 0,0405 |
| B | 1098.3 | 2051.3 | 0,606 | 0,802 | 4950 | 0,0356 |
| S' | 1124.4 | 2109.8 | 0,615 | 0,802 | 5033 | 0,0360 |
| B8 | 1096.3 | 2047.0 | 0,607 | 0,803 | 4962 | 0,0347 |
| Mg | 1244.3 | 2330.2 | 0,632 | 0,801 | 5555 | 0,0423 |
| Mi | 1165.7 | 2180.6 | 0,613 | 0,804 | 5200 | 0,0397 |
| Mc | 1198.7 | 2242.7 | 0,607 | 0,802 | 5405 | 0,0325 |
| S1 | 1194.2 | 2238.8 | 0,616 | 0,800 | 5280 | 0,0364 |
| S2 | 1163.3 | 2169.8 | 0,612 | 0,802 | 5192 | 0,0370 |
| S3 | 1229.2 | 2298.1 | 0,622 | 0,801 | 5517 | 0,0410 |
| B1 | 1106.4 | 2059.1 | 0,602 | 0,803 | 5032 | 0,0337 |
| B2 | 1115.6 | 2082.6 | 0,604 | 0,802 | 5035 | 0,0325 |
| B3 | 1105.0 | 2054.3 | 0,607 | 0,802 | 5008 | 0,0320 |

Correlação média dos erros da mediana crua (y − q0.5) entre os membros: C: extra–extra 0,821, P–extra 0,895; S: extra–extra 0,828, P–extra 0,898; B: extra–extra 0,970, P–extra 0,963; S': extra–extra 0,739, P–extra 0,832; B8: extra–extra 0,971, P–extra 0,962.

### Ganhos de CRPS completo (IC 95 % de bloco de 7 dias; limite inferior no primeiro nível do Holm, 99,17 %) e de RMSE da mediana (IC 95 %)

**NE solar**

| comparação | CRPS (95 %) | lim. inf. 99,17 % | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2026 |
|---|---|---|---|---|---|---|
| C vs P | +1,30 % [+0,61; +1,94] | +0,38 % | +0,54 % | +2,24 % | +1,15 % [+0,46; +1,77] | +1,91 % |
| S vs P | +0,94 % [+0,28; +1,53] | +0,10 % | +0,32 % | +1,70 % | +0,87 % [+0,22; +1,51] | +1,32 % |
| B vs P | +0,53 % [-0,41; +1,42] | -0,58 % | -0,63 % | +1,95 % | +0,81 % [-0,31; +1,92] | +1,79 % |
| C vs S | +0,37 % [-0,08; +0,82] | -0,24 % | +0,22 % | +0,55 % | +0,27 % [-0,19; +0,69] | +0,60 % |
| C vs B | +0,78 % [-0,15; +1,71] | -0,41 % | +1,16 % | +0,30 % | +0,34 % [-0,86; +1,42] | +0,12 % |
| S' vs P | +1,23 % [+0,58; +1,86] | +0,33 % | +0,91 % | +1,61 % | +1,00 % [+0,33; +1,66] | +1,22 % |
| S vs S' | -0,29 % [-0,77; +0,19] | -0,97 % | -0,60 % | +0,09 % | -0,13 % [-0,65; +0,40] | +0,10 % |
| C vs S' | +0,08 % [-0,41; +0,59] | -0,72 % | -0,38 % | +0,65 % | +0,15 % [-0,44; +0,68] | +0,69 % |
| B8 vs P | +0,58 % [-0,51; +1,62] | -0,81 % | -0,66 % | +2,11 % | +0,67 % [-0,61; +2,04] | +1,68 % |
| B8 vs B | +0,05 % [-0,24; +0,35] | -0,32 % | -0,03 % | +0,16 % | -0,14 % [-0,44; +0,19] | -0,11 % |
| C vs B8 | +0,73 % [-0,35; +1,75] | -0,54 % | +1,19 % | +0,14 % | +0,48 % [-0,84; +1,68] | +0,23 % |
| Mg vs P | -1,88 % [-3,33; -0,49] | -3,96 % | -1,94 % | -1,81 % | -1,80 % [-3,23; -0,46] | -1,84 % |
| Mi vs P | -1,83 % [-3,07; -0,49] | -3,41 % | -3,43 % | +0,12 % | -0,92 % [-2,27; +0,44] | +0,96 % |
| Mc vs P | -1,62 % [-2,96; -0,55] | -3,37 % | -2,87 % | -0,09 % | -1,76 % [-3,33; -0,42] | -0,40 % |
| S1 vs P | -0,12 % [-0,98; +0,66] | -1,23 % | -0,10 % | -0,14 % | +0,43 % [-0,62; +1,32] | +0,45 % |
| S2 vs P | -1,69 % [-2,99; -0,44] | -3,27 % | -3,28 % | +0,26 % | -1,59 % [-2,83; -0,23] | -0,24 % |
| S3 vs P | -1,81 % [-3,02; -0,66] | -3,47 % | -2,71 % | -0,71 % | -1,64 % [-2,81; -0,39] | -0,96 % |
| B1 vs P | -1,28 % [-2,74; +0,04] | -3,14 % | -3,20 % | +1,07 % | -0,62 % [-2,20; +0,84] | +1,20 % |
| B2 vs P | -0,70 % [-1,92; +0,47] | -2,35 % | -2,21 % | +1,15 % | -0,32 % [-1,87; +1,25] | +0,74 % |
| B3 vs P | -0,52 % [-1,81; +0,80] | -2,20 % | -1,89 % | +1,16 % | -0,10 % [-1,67; +1,45] | +1,32 % |

**NE eólica**

| comparação | CRPS (95 %) | lim. inf. 99,17 % | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2026 |
|---|---|---|---|---|---|---|
| C vs P | +0,10 % [-1,30; +1,30] | -1,57 % | +0,34 % | -0,24 % | +0,25 % [-1,19; +1,50] | -0,14 % |
| S vs P | +0,43 % [-0,89; +1,75] | -1,39 % | +0,62 % | +0,16 % | +0,55 % [-0,93; +1,99] | +0,48 % |
| B vs P | +2,08 % [+1,58; +2,64] | +1,48 % | +1,99 % | +2,21 % | +2,64 % [+2,06; +3,28] | +2,62 % |
| C vs S | -0,33 % [-0,86; +0,19] | -1,04 % | -0,28 % | -0,40 % | -0,30 % [-0,88; +0,25] | -0,63 % |
| C vs B | -2,03 % [-3,36; -0,87] | -3,80 % | -1,69 % | -2,51 % | -2,46 % [-3,96; -1,17] | -2,84 % |
| S' vs P | -0,24 % [-2,65; +2,16] | -3,31 % | +0,29 % | -0,99 % | -0,14 % [-2,96; +2,55] | -1,17 % |
| S vs S' | +0,66 % [-0,70; +1,94] | -1,18 % | +0,32 % | +1,14 % | +0,69 % [-0,88; +2,18] | +1,63 % |
| C vs S' | +0,34 % [-1,09; +1,66] | -1,82 % | +0,05 % | +0,74 % | +0,38 % [-1,30; +1,92] | +1,01 % |
| B8 vs P | +2,27 % [+1,64; +2,95] | +1,46 % | +2,31 % | +2,21 % | +2,84 % [+2,16; +3,59] | +2,60 % |
| B8 vs B | +0,19 % [-0,07; +0,44] | -0,15 % | +0,32 % | +0,00 % | +0,21 % [-0,03; +0,44] | -0,02 % |
| C vs B8 | -2,22 % [-3,55; -1,13] | -3,98 % | -2,01 % | -2,51 % | -2,67 % [-4,09; -1,44] | -2,81 % |
| Mg vs P | -10,93 % [-14,13; -7,97] | -15,56 % | -9,43 % | -13,04 % | -10,60 % [-14,16; -7,29] | -11,12 % |
| Mi vs P | -3,92 % [-6,13; -1,87] | -7,04 % | -2,97 % | -5,27 % | -3,50 % [-5,98; -1,20] | -4,38 % |
| Mc vs P | -6,86 % [-8,68; -4,76] | -9,54 % | -6,13 % | -7,88 % | -6,45 % [-8,73; -4,12] | -8,51 % |
| S1 vs P | -6,47 % [-8,83; -4,11] | -9,46 % | -5,53 % | -7,79 % | -6,26 % [-8,78; -3,84] | -8,00 % |
| S2 vs P | -3,71 % [-5,54; -1,55] | -6,26 % | -3,53 % | -3,96 % | -2,99 % [-5,29; -0,57] | -2,05 % |
| S3 vs P | -9,59 % [-12,57; -6,77] | -13,58 % | -7,77 % | -12,15 % | -9,08 % [-12,39; -5,71] | -10,29 % |
| B1 vs P | +1,37 % [+0,53; +2,22] | +0,34 % | +1,12 % | +1,72 % | +2,27 % [+1,18; +3,32] | +1,97 % |
| B2 vs P | +0,54 % [-0,32; +1,55] | -0,55 % | +0,32 % | +0,87 % | +1,15 % [+0,14; +2,33] | +1,86 % |
| B3 vs P | +1,49 % [+0,73; +2,32] | +0,41 % | +1,75 % | +1,12 % | +2,50 % [+1,78; +3,29] | +2,06 % |

### Família F94 (Holm, m = 6, forma de intervalos)

| id | série | comparação | CRPS (95 %) | limites inferiores nos níveis 0,05/6 … 0,05/1 | rejeitada |
|---|---|---|---|---|---|
| F1 | NE solar | C contra S | +0,37 % [-0,08; +0,82] | -0,24 % / -0,24 % / -0,24 % / -0,23 % / -0,18 % / -0,08 % | não |
| F2 | NE solar | C contra B | +0,78 % [-0,15; +1,71] | -0,41 % / -0,36 % / -0,35 % / -0,31 % / -0,25 % / -0,15 % | não |
| F3 | NE solar | S contra P | +0,94 % [+0,28; +1,53] | +0,10 % / +0,11 % / +0,15 % / +0,17 % / +0,20 % / +0,28 % | sim (passo 1) |
| F4 | NE solar | B contra P | +0,53 % [-0,41; +1,42] | -0,58 % / -0,54 % / -0,54 % / -0,52 % / -0,48 % / -0,41 % | não |
| F5 | NE eólica | S contra P | +0,43 % [-0,89; +1,75] | -1,39 % / -1,36 % / -1,31 % / -1,22 % / -1,04 % / -0,89 % | não |
| F6 | NE eólica | B contra P | +2,08 % [+1,58; +2,64] | +1,48 % / +1,48 % / +1,49 % / +1,50 % / +1,52 % / +1,58 % | sim (passo 1) |

Item 6 da atribuição (NE solar, 2026 ≥ 0): C contra S vale, C contra B vale.

**Leitura de atribuição (NE solar):** **não se distingue de conjunto**: um conjunto genérico do mesmo tamanho já ganha de P, e C não ganha dele com IC > 0.

<!-- H94 {"reading": "conjunto", "rejected": {"F1": false, "F2": false, "F3": true, "F4": false, "F5": false, "F6": true}} -->

### Portão G94 (S e B como candidatos a sombra)

| item | NE solar S | NE solar B | NE eólica S | NE eólica B |
|---|---|---|---|---|
| 1 CRPS contra P, rejeitada em F94 | vale | não vale | não vale | vale |
| 2 item 6: ganho em 2026 ≥ 0 | vale | vale | vale | vale |
| 3 RMSE da mediana ≥ 0 | vale | vale | vale | vale |
| 4 cobertura 0,80 ± 0,02 | vale | vale | vale | vale |
| 5 P bit a bit com o cache | vale | vale | vale | vale |
| **G94** | **vale** | **não vale** | **não vale** | **vale** |

### Família de Holm da promoção (relato)

- NE solar S: 2026 CRPS +1,70 % [+0,86; +2,47], RMSE +1,32 % [+0,35; +2,28] → entra na família.
- NE solar B: 2026 CRPS +1,95 % [+0,56; +3,43], RMSE +1,79 % [+0,26; +3,52] → não entra na família.
- NE eólica S: 2026 CRPS +0,16 % [-2,04; +2,22], RMSE +0,48 % [-1,98; +2,70] → não entra na família.
- NE eólica B: 2026 CRPS +2,21 % [+1,35; +3,17], RMSE +2,62 % [+1,84; +3,48] → entra na família.

### Definição padrão (descritiva): NMAE e NRMSE em % da capacidade no momento, contra o ONS

Mediana da grade de cada braço, horas pontuadas em que o ONS existe (solar: `clearsky_ghi` > 0), capacidade ANEEL SIGA do dia-alvo, corte > 1 % da capacidade (`standard_metrics`), IC 95 % de bloco de 7 dias, pontos percentuais.

**NE solar**

| horas | dias | métrica | P | C | S | B | S' | B8 | prev | prog | C − P | S − P | B − P | C − S | C − B | P − prev |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| todas | 644 | NMAE | 6,71 [6,41; 7,05] | 6,63 [6,30; 6,97] | 6,64 [6,31; 6,99] | 6,67 [6,35; 6,98] | 6,63 [6,31; 6,98] | 6,67 [6,35; 6,99] | 12,67 [11,72; 13,63] | 5,96 [5,70; 6,30] | -0,09 [-0,13; -0,03] | -0,07 [-0,12; -0,03] | -0,05 [-0,13; +0,03] | -0,02 [-0,05; +0,02] | -0,04 [-0,11; +0,04] | -5,96 [-6,98; -4,96] |
| todas | 644 | NRMSE | 9,03 [8,58; 9,52] | 8,94 [8,47; 9,43] | 8,95 [8,48; 9,46] | 8,96 [8,50; 9,44] | 8,94 [8,47; 9,46] | 8,97 [8,50; 9,46] | 18,22 [16,99; 19,38] | 8,07 [7,68; 8,54] | -0,09 [-0,15; -0,04] | -0,08 [-0,13; -0,03] | -0,07 [-0,17; +0,03] | -0,02 [-0,06; +0,03] | -0,03 [-0,12; +0,08] | -9,19 [-10,37; -7,93] |
| com corte | 618 | NMAE | 7,62 [7,23; 8,04] | 7,50 [7,10; 7,95] | 7,54 [7,14; 7,98] | 7,56 [7,16; 7,96] | 7,53 [7,12; 7,98] | 7,56 [7,16; 7,96] | 16,17 [15,10; 17,21] | 6,73 [6,38; 7,19] | -0,12 [-0,18; -0,05] | -0,08 [-0,13; -0,02] | -0,06 [-0,17; +0,04] | -0,04 [-0,08; +0,01] | -0,06 [-0,15; +0,05] | -8,54 [-9,60; -7,46] |
| com corte | 618 | NRMSE | 9,88 [9,34; 10,47] | 9,76 [9,21; 10,36] | 9,80 [9,25; 10,39] | 9,80 [9,26; 10,36] | 9,78 [9,23; 10,41] | 9,81 [9,26; 10,38] | 21,28 [20,04; 22,39] | 8,86 [8,35; 9,45] | -0,12 [-0,18; -0,05] | -0,08 [-0,14; -0,03] | -0,08 [-0,21; +0,03] | -0,03 [-0,08; +0,02] | -0,04 [-0,15; +0,10] | -11,40 [-12,54; -10,15] |
| sem corte | 626 | NMAE | 4,45 [3,99; 4,83] | 4,44 [3,98; 4,83] | 4,40 [3,96; 4,77] | 4,44 [4,01; 4,80] | 4,39 [3,95; 4,78] | 4,44 [4,02; 4,79] | 3,95 [3,65; 4,26] | 4,02 [3,70; 4,35] | -0,00 [-0,08; +0,07] | -0,05 [-0,10; +0,00] | -0,01 [-0,11; +0,07] | +0,05 [+0,00; +0,09] | +0,00 [-0,09; +0,09] | +0,50 [+0,22; +0,73] |
| sem corte | 626 | NRMSE | 6,43 [5,89; 6,85] | 6,43 [5,87; 6,84] | 6,37 [5,83; 6,78] | 6,41 [5,91; 6,79] | 6,36 [5,80; 6,78] | 6,41 [5,90; 6,79] | 5,52 [5,15; 5,90] | 5,64 [5,24; 6,05] | -0,00 [-0,10; +0,08] | -0,06 [-0,14; +0,01] | -0,02 [-0,18; +0,11] | +0,06 [-0,01; +0,11] | +0,02 [-0,13; +0,15] | +0,91 [+0,50; +1,25] |

**NE eólica**

| horas | dias | métrica | P | C | S | B | S' | B8 | prev | prog | C − P | S − P | B − P | C − S | C − B | P − prev |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| todas | 644 | NMAE | 5,08 [4,85; 5,35] | 5,08 [4,83; 5,35] | 5,06 [4,81; 5,33] | 4,95 [4,70; 5,21] | 5,09 [4,84; 5,37] | 4,94 [4,69; 5,21] | 5,71 [5,32; 6,14] | 3,61 [3,42; 3,80] | -0,00 [-0,07; +0,06] | -0,03 [-0,09; +0,04] | -0,14 [-0,17; -0,11] | +0,02 [-0,01; +0,05] | +0,13 [+0,07; +0,21] | -0,62 [-1,04; -0,17] |
| todas | 644 | NRMSE | 6,61 [6,30; 6,96] | 6,59 [6,28; 6,94] | 6,57 [6,25; 6,92] | 6,44 [6,12; 6,80] | 6,62 [6,30; 6,97] | 6,42 [6,10; 6,78] | 8,12 [7,47; 8,74] | 4,75 [4,49; 4,99] | -0,02 [-0,10; +0,07] | -0,04 [-0,13; +0,06] | -0,17 [-0,21; -0,14] | +0,02 [-0,02; +0,06] | +0,16 [+0,07; +0,24] | -1,51 [-2,10; -0,85] |
| com corte | 602 | NMAE | 4,82 [4,56; 5,14] | 4,72 [4,46; 5,02] | 4,69 [4,44; 4,99] | 4,68 [4,41; 4,99] | 4,62 [4,39; 4,91] | 4,67 [4,40; 4,98] | 6,31 [5,81; 6,84] | 3,24 [3,07; 3,42] | -0,10 [-0,16; -0,04] | -0,13 [-0,18; -0,08] | -0,14 [-0,18; -0,11] | +0,03 [+0,01; +0,06] | +0,04 [-0,02; +0,10] | -1,49 [-1,96; -1,01] |
| com corte | 602 | NRMSE | 6,39 [6,01; 6,78] | 6,21 [5,86; 6,59] | 6,18 [5,83; 6,54] | 6,20 [5,82; 6,60] | 6,06 [5,74; 6,40] | 6,17 [5,79; 6,57] | 9,04 [8,34; 9,79] | 4,26 [4,04; 4,51] | -0,17 [-0,25; -0,09] | -0,21 [-0,29; -0,13] | -0,19 [-0,23; -0,15] | +0,04 [+0,01; +0,08] | +0,02 [-0,06; +0,10] | -2,66 [-3,30; -2,01] |
| sem corte | 461 | NMAE | 5,64 [5,33; 5,99] | 5,84 [5,47; 6,23] | 5,84 [5,45; 6,24] | 5,51 [5,19; 5,85] | 6,08 [5,64; 6,54] | 5,52 [5,18; 5,86] | 4,43 [4,14; 4,69] | 4,40 [4,11; 4,66] | +0,20 [+0,08; +0,33] | +0,20 [+0,06; +0,34] | -0,13 [-0,19; -0,08] | +0,00 [-0,05; +0,06] | +0,33 [+0,22; +0,46] | +1,21 [+0,86; +1,61] |
| sem corte | 461 | NRMSE | 7,06 [6,67; 7,47] | 7,34 [6,89; 7,82] | 7,35 [6,87; 7,83] | 6,92 [6,53; 7,34] | 7,68 [7,14; 8,26] | 6,93 [6,53; 7,35] | 5,69 [5,29; 6,04] | 5,67 [5,26; 6,02] | +0,27 [+0,12; +0,43] | +0,29 [+0,10; +0,46] | -0,14 [-0,21; -0,07] | -0,02 [-0,09; +0,05] | +0,41 [+0,27; +0,56] | +1,37 [+0,95; +1,90] |

### Custo (tempo de treino)

Tempo de parede do walk-forward inteiro (um ajuste por mês, três boosters em paralelo, `n_jobs` = 1 cada) com `nice -n 15` numa máquina compartilhada; ordem de grandeza, não benchmark.

| série | membro | features | ajustes | total (s) | por ajuste (s) |
|---|---|---|---|---|---|
| NE solar | P | 60 | 25 | 20 | 0.8 |
| NE solar | Mg | 30 | 25 | 10 | 0.4 |
| NE solar | Mi | 30 | 25 | 10 | 0.4 |
| NE solar | Mc | 30 | 25 | 10 | 0.4 |
| NE solar | S1 | 30 | 25 | 10 | 0.4 |
| NE solar | S2 | 30 | 25 | 11 | 0.4 |
| NE solar | S3 | 30 | 25 | 11 | 0.4 |
| NE solar | S'1 | 30 | 25 | 11 | 0.5 |
| NE solar | S'2 | 30 | 25 | 11 | 0.4 |
| NE solar | S'3 | 30 | 25 | 10 | 0.4 |
| NE solar | B1 | 60 | 25 | 16 | 0.6 |
| NE solar | B2 | 60 | 25 | 17 | 0.7 |
| NE solar | B3 | 60 | 25 | 17 | 0.7 |
| NE solar | B4 | 60 | 25 | 17 | 0.7 |
| NE solar | B5 | 60 | 25 | 16 | 0.7 |
| NE solar | B6 | 60 | 25 | 16 | 0.7 |
| NE solar | B7 | 60 | 25 | 16 | 0.6 |
| NE eólica | P | 60 | 25 | 22 | 0.9 |
| NE eólica | Mg | 30 | 25 | 11 | 0.5 |
| NE eólica | Mi | 30 | 25 | 11 | 0.5 |
| NE eólica | Mc | 30 | 25 | 11 | 0.4 |
| NE eólica | S1 | 30 | 25 | 11 | 0.5 |
| NE eólica | S2 | 30 | 25 | 11 | 0.5 |
| NE eólica | S3 | 30 | 25 | 11 | 0.5 |
| NE eólica | S'1 | 30 | 25 | 11 | 0.5 |
| NE eólica | S'2 | 30 | 25 | 11 | 0.4 |
| NE eólica | S'3 | 30 | 25 | 11 | 0.4 |
| NE eólica | B1 | 60 | 25 | 17 | 0.7 |
| NE eólica | B2 | 60 | 25 | 17 | 0.7 |
| NE eólica | B3 | 60 | 25 | 17 | 0.7 |
| NE eólica | B4 | 60 | 25 | 17 | 0.7 |
| NE eólica | B5 | 60 | 25 | 17 | 0.7 |
| NE eólica | B6 | 60 | 25 | 17 | 0.7 |
| NE eólica | B7 | 60 | 25 | 17 | 0.7 |

- NE solar: carga média (1, 5, 15 min) no início 4.8, 6.9, 6.4 e no fim 8.8, 7.7, 6.8.
- NE eólica: carga média (1, 5, 15 min) no início 7.5, 7.5, 6.8 e no fim 8.9, 8.1, 7.2.

### Reprodução

Duas execuções seguidas (`--stage describe`, 2026-10-24 13:45 e 13:55 BRT) dão `gate.json` idêntico em todas as métricas (só o tempo de parede e a carga média mudam). P reproduz o cache de produção e C reproduz os quantis crus e o CRPS da H91, bit a bit, nas duas séries. Os membros de bagging passam pelo próprio `operational_d1.walk_forward` (só o `D1QuantileModel` recebe os quatro parâmetros do registro) e pela mesma entrega de produção.

### Leitura (descritiva, não é veredito)

1. **NE solar: o ganho da H91 não se distingue de um conjunto genérico.** C contra S +0,37 % [−0,08; +0,82] e C contra B +0,78 % [−0,15; +1,71] (IC 95 %), nenhuma rejeitada na F94; o subespaço aleatório S já ganha de P, +0,94 % [+0,28; +1,53] (rejeitada, F3), e a segunda partição S′ chega a +1,23 % [+0,58; +1,86], a 0,08 % de C. As estimativas pontuais ainda favorecem C (+0,37 % e +0,78 %, ambas ≥ 0 em 2026): uma vantagem pequena da partição por NWP não está excluída, mas não aparece com IC > 0. A diversidade conta mais que a origem: C tem os membros extras menos correlacionados entre si (0,927 contra 0,951 em S e 0,978 em B) e é o melhor conjunto, B o mais correlacionado e o pior.
2. **NE solar, bagging:** B +0,53 % [−0,41; +1,42] (2025 −0,63 %, 2026 +1,95 %) e B8 +0,58 %: mais membros de bagging não ajudam (B8 contra B +0,05 %).
3. **NE eólica: o bagging ganha, e o ganho vem sobretudo de cada membro.** B contra P +2,08 % [+1,58; +2,64] (F6 rejeitada, 2025 +1,99 %, 2026 +2,21 %, RMSE +2,64 %), G94 vale; B8 +2,27 %. Mas um membro sozinho (B1 +1,37 % [+0,53; +2,22], B3 +1,49 %) já ganha de P: amostrar linhas e colunas regulariza o LightGBM de produção, e a média soma cerca de 0,6 ponto sobre o melhor membro (B3) e 1,0 sobre a média dos três (+1,13 %). É um resultado surpreendente, reproduzido no caminho de produção (mesmo walk-forward, mesmo calibrador, P bit a bit) e em duas execuções, com as frações fixadas antes, sem escolha com dados; continua desenvolvimento. O subespaço não ajuda a eólica (S +0,43 % [−0,89; +1,75], S′ −0,24 %), como os modelos por NWP da H91: na eólica o modelo precisa das colunas de todos os NWPs juntas.
4. **Candidatos (rótulo máximo, nada declarado):** G94 vale em S na solar e em B na eólica, e os dois entrariam na família de promoção pelo recorte de 2026 (solar S +1,70 % [+0,86; +2,47]; eólica B +2,21 % [+1,35; +3,17]). Na solar, C (H91) continua candidata e é o conjunto de melhor ponto; S é o controle que a iguala dentro do IC.
5. **Contra o ONS nas horas sem corte:** solar S 4,40 %, C 4,44 %, P 4,45 %, ONS 3,95 %; eólica B 5,51 % contra P 5,64 % (−0,13 pp [−0,19; −0,08]), o primeiro braço que reduz a distância nas horas sem corte, ainda longe do ONS (4,43 %).
6. **Custo:** um membro de bagging custa 0,6 a 0,8 s por ajuste mensal (60 features), um de subespaço 0,4 a 0,6 s; carga média 5 a 10 na máquina durante a execução.
7. **O que fica para outro registro:** que um único LightGBM com `subsample` 0,8 e `colsample_bytree` 0,5 ganhe da produção na eólica sugere que os `_PARAMS` de produção sub-regularizam a eólica do NE; testar isso (sem média, ou com outras frações) é hipótese nova, nascida deste dado.
