# Regularização do LightGBM quantílico do NE escolhida em 2024 (H98)

## Pré-registro

Escrito em 2026-10-24 **antes** de qualquer código de estudo e de qualquer número desta hipótese. Nenhum LightGBM do NE foi ajustado com a grade de regularização definida abaixo (salvo o ponto da H94, citado), e nenhum CRPS, RMSE, cobertura, PIT, NMAE ou ganho dos braços R, RB, Rp e Rh, nem de nenhuma combinação da grade em 2024, foi calculado. Os únicos números vistos são os já registrados em `ne_ensemble_control.md` (H94), citados abaixo, e as contagens de linhas do quadro de 2024 (abaixo, "Dados"). Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo (`scripts/shadow.py scoreboard`), com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** (item 7), antes do código. Regra do sha256 do texto: da linha `## Pré-registro` até a linha anterior a `## Resultado` ou a `## Desvio do pré-registro` (a primeira que houver, ou o fim do arquivo), sem as quebras de linha finais (`algo_gate.prereg_sha`).

O estudo tem uma só parte, **H98a**: a escolha dos parâmetros numa validação de 2024 e um teste retrospectivo de desenvolvimento em 2025-01-01..2026-10-12. Ela decide só se a regularização escolhida vira candidata a sombra. Uma sombra prospectiva pediria o seu próprio pré-registro, por quem a declara (Tier 1).

### Origem da hipótese, e o que ela já viu

1. **A H94** (`ne_ensemble_control.md`, commits 9a51a0a, f59f61e e 0116f21): na eólica do NE, um único LightGBM de produção com `subsample` 0,8, `subsample_freq` 1 e `colsample_bytree` 0,5 já ganha de P em CRPS completo (B1 +1,37 % [+0,53; +2,22], B3 +1,49 %, B2 +0,54 %, IC 95 %), e a média de P com três desses membros (B) +2,08 % [+1,58; +2,64]. Na solar os mesmos membros perdem de P (B1 −1,28 %, B2 −0,70 %, B3 −0,52 %) e B fica em +0,53 % [−0,41; +1,42]. A leitura 7 da H94: os `_PARAMS` de produção (`src/models/d1.py`: 31 folhas, 300 árvores, taxa 0,05, `min_child_samples` 20, sem amostragem de linhas nem de colunas, sem penalidade L2) sub-regularizam a eólica do NE.
2. **O que isso contamina, declarado:** os números da H94 são do período de desenvolvimento, que este estudo também usa como teste. Eles motivaram a hipótese e a **forma** da grade (os eixos e o ponto 0,8 / 0,5 dentro dela), mas a **escolha** do ponto da grade sai só de 2024, por código e por um critério fixado aqui. Por isso o teste em 2025–2026 não é cego: um ganho de R é, no máximo, desenvolvimento.
3. **A validação de 2024 do projeto** (`advanced_d1.md`, H33–H37, usinas eólicas; a grade de hiperparâmetros é a H34): walk-forward igual ao de produção com refit mensal, alvos desde 2024-03-06, meses 2024-04 e 2024-05 como aquecimento do calibrador e seleção nos dias de emissão 2024-06-01..2024-12-29. Esta H98 usa a mesma janela no NE (detalhes abaixo). Ali a grade de hiperparâmetros das usinas encolheu da validação para o teste (+7,6 % previsto, +2,5 % medido em Cacimbas), o efeito esperado de escolher em 7 meses.
4. **O que não foi visto:** nenhuma combinação da grade foi pontuada em 2024 no NE; fora o ponto (0,8; 0,5; 20) com sementes 1 a 7 da H94, nenhuma foi ajustada no NE em período nenhum.

### Hipótese

Na D+1 do NE, o LightGBM quantílico de produção com a regularização (`subsample`, `colsample_bytree`, `min_child_samples`) escolhida, numa grade fixa de 18 combinações, pelo CRPS completo entregue da validação de 2024 reduz o CRPS completo entregue de 2025-01-01..2026-10-12 contra os `_PARAMS` de produção, na eólica e na solar, e a escolha de 2024 não é pior que uma combinação sorteada da mesma grade.

### Séries

`ne_eol` e `ne_sol`, as duas decisivas, cada uma com a sua escolha. Emissão em D 13:00 BRT, alvo D+1 00 a 23 h, UTC−3 (Fortaleza). Sem série de controle (as usinas não entram).

### Dados

O quadro de produção da série (`recency_weights.ne_world`, `operational_d1._multi_frames` com GFS + IFS + ICON, 60 features: 15 não-NWP e 45 `nwp_*`), caches de NWP lidos como estão (`NEML_NWP_OFFLINE=1`) e toda conexão de rede recusada (`standard_metrics._forbid_network`). Contagem do quadro (a única coisa contada antes deste registro): linhas com `y` e NWP completo a partir dos dias de emissão de 2024-03 (617 linhas em 2024-03, depois 720 a 744 por mês até 2024-12, nas duas séries); antes de 2024-03 o NWP está vazio, como em produção (`NWP_TRAIN_START` = 2024-03-01).

### A receita (fixada aqui; mudar qualquer item é outro nome e outro registro)

1. **Os modelos.** `models.d1.D1QuantileModel` com `params` = as chaves trocadas da combinação (o resto de `_PARAMS` intacto, `random_state` 0), ajustado pelo próprio `operational_d1.fit_month_model` (refit mensal; treino: `issue_date` ≥ `NWP_TRAIN_START` e `target_time` ≤ `obs_cutoff(m)`; mesmo `assert_nwp_complete`). A combinação de produção passa `params` vazio e é o `operational_d1.walk_forward` de produção.
2. **A grade (18 combinações, nesta ordem):** `subsample` ∈ {1,0; 0,8; 0,6} × `colsample_bytree` ∈ {1,0; 0,7; 0,5} × `min_child_samples` ∈ {20; 40} (produção e 2× produção), `itertools.product` nessa ordem de eixos e de valores; a primeira é a de produção. Só as chaves diferentes de produção entram em `params`: `subsample` < 1 entra com `subsample_freq` = 1 (sem ela o LightGBM não amostra linhas); `colsample_bytree` < 1 entra sozinho; `min_child_samples` 40 entra sozinho.
3. **Fora da grade, declarado:** `reg_lambda` (no objetivo quantílico o LightGBM recalcula a saída de cada folha como o quantil dos resíduos dela, e a L2 age só no ganho do split com hessiana constante, onde se sobrepõe a `min_child_samples`; um quarto eixo dobraria a grade para 36 numa validação de 7 meses), número de folhas, de árvores e taxa de aprendizado, e parada antecipada. Mudar qualquer um é outro registro.
4. **A entrega.** O pós-processamento de produção (`recency_weights.deliver_ne`): o calibrador de produção sobre os resíduos do **próprio braço** (grade de 99 níveis), mediana, intervalo e grade recortados a [0, capacidade SIGA do dia de emissão].

### A escolha em 2024 (validação)

- **Quadro da validação:** só as linhas com dia de emissão ≤ **2024-12-30** (todos os alvos ≤ 2024-12-31 23:00; nenhuma linha de 2025 entra, nem como rótulo nem como feature). A função de escolha recebe o quadro inteiro e corta ela mesma; o teste 2 abaixo prova que ela não lê mais nada.
- **Walk-forward:** um ajuste por mês de emissão de 2024-04 a 2024-12 (`fit_month_model` com o corte do mês; o modelo de 2024-04 treina com os alvos de março).
- **Entrega:** `deliver_ne` sobre as linhas de 2024-04-01..2024-12-30 de cada combinação; o conformal aquece em 2024-04 e 2024-05 (não pontuados).
- **Pontuação:** CRPS completo (99 níveis, grade alinhada entregue) médio nas linhas de emissão **2024-06-01..2024-12-30** com `y`, grade e intervalo finitos em **todas** as combinações (as mesmas linhas para as 18), solar com `clearsky_ghi` > 0.
- **R** = a combinação de menor CRPS médio; empate exato, a primeira na ordem da grade. Parâmetros escolhidos com dados: **1** (o índice da grade, por série). Pontuações de seleção: 18 × 2 = **36**.
- Se R for a combinação de produção numa série, a hipótese nessa série perde o objeto: R ≡ P e o portão não vale (relatado como "2024 escolheu a produção").

### Braços no teste (2025-01-01..2026-10-12)

Todos sobre as mesmas linhas (dia de emissão em 2025-01-01..2026-10-12, `y`, q50 e grade densa finitos em todos; solar com `clearsky_ghi` > 0), walk-forward de produção (meses desde 2024-10, aquecimento do conformal desde 2024-10-01), cada série com a sua R:

- **P** = produção recalculada (`operational_d1.walk_forward`), que tem de reproduzir o cache de produção **bit a bit** (q0.1, q0.5 e q0.9 crus contra `operational_d1_preds_{eol,sol}_b_mnwp.parquet`, |Δ| máx. 0, nenhuma linha faltante); senão é defeito do estudo e o resultado não é lido.
- **R** = um LightGBM com a combinação escolhida em 2024, `random_state` 0. É o braço primário.
- **Rp** (placebo) = um LightGBM com uma combinação **sorteada**: as combinações da grade em ordem, sem a de produção e sem R (16, ou 17 se R for a de produção), e o índice `numpy.random.default_rng(98).integers(n)` sobre essa lista, `random_state` 0. Mesma grade, mesmo custo, nenhuma informação de 2024.
- **RB** (descritivo) = média com pesos iguais dos quantis **crus** de quatro LightGBMs com a combinação R e `random_state` ∈ {0, 1, 2, 3} (o primeiro é R), por linha e nível, depois ordenada (`ne_per_nwp.combine`), e a mesma entrega. Se R não amostra linhas nem colunas, as quatro sementes dão o mesmo modelo e RB ≡ R (relatado).
- **Rh** (descritivo) = o ponto da H94, (0,8; 0,5; 20), `random_state` 0, com a mesma entrega: o ponto que o desenvolvimento já indicou, para medir o que a escolha de 2024 ganha ou perde contra ele. Se R = Rh, os dois são o mesmo braço (relatado).

### H98a: métricas e portão

#### Métricas

- **Primária:** ganho relativo do **CRPS completo** (99 níveis, grade alinhada) `1 − CRPS_a / CRPS_b`, IC de bloco móvel de 7 dias (1000 sorteios, semente 0, `algo_gate.block_skill_ci`), nos níveis do Holm abaixo; o IC de 95 % é reportado ao lado.
- **Família F98 (m = 4, Holm na forma de intervalos, α = 0,05):**
  - F1: R contra P, `ne_eol`;
  - F2: R contra P, `ne_sol`;
  - F3: R contra Rp, `ne_eol`;
  - F4: R contra Rp, `ne_sol`.
  Passo j (j hipóteses já rejeitadas): toda hipótese restante cujo limite inferior do IC de nível 1 − 0,05 / (4 − j) seja > 0 é rejeitada; repete-se até nenhuma nova rejeição.
- **Secundárias:** ganho do RMSE da mediana da grade (IC 95 %, `models.d1.block_bootstrap_skill`); cobertura do intervalo de 80 % entregue; largura; P(y ≤ q50); PIT de 10 classes (desvio máximo); por ano.
- **Descritivas (não decidem):** a tabela de 2024 (CRPS das 18 combinações e ganho contra a de produção, por série); RB contra P e contra R; Rh contra P e contra R; Rp contra P.
- **Definição padrão (descritiva, `scripts/experiments/standard_metrics.py`):** NMAE e NRMSE em % da capacidade no momento (`standard_metrics.siga_capacity`) da mediana da grade de P, R, RB, Rp e Rh e do ONS `val_previsao` e `val_programado` (`standard_metrics.ne_ons`), nas linhas pontuadas em que o ONS existe, em todas as horas, com corte e sem corte (`standard_metrics.cut_state`, corte > 1 % da capacidade), IC 95 % de bloco de 7 dias, e as diferenças R − P, RB − P, R − Rp e P − `val_previsao` (`standard_metrics.score`).
- **Custo:** tempo de parede de cada walk-forward de teste e por ajuste mensal, e da grade inteira de 2024; carga média (`os.getloadavg`) no início e no fim; máquina compartilhada, `nice -n 15`, 3 threads (`n_jobs` = 1 por booster, três boosters por ajuste); ordem de grandeza, não benchmark.

#### Portão G98 (R vira candidata a sombra?)

Calculado por `scripts/experiments/ne_regularization.py --stage describe`, a criar depois do commit deste registro. Vale na série s se, ao mesmo tempo:

1. **CRPS contra a produção:** R ≠ produção e a hipótese "R contra P" de s (F1 ou F2) rejeitada na família F98;
2. **Item 6:** estimativa pontual do ganho de CRPS de R contra P em 2026-01-01..2026-10-12 ≥ 0;
3. **RMSE da mediana:** ganho pontual de R contra P ≥ 0;
4. **Calibração:** cobertura do intervalo de 80 % entregue de R em **0,80 ± 0,02**;
5. **Placebo:** estimativa pontual do ganho de CRPS de R contra Rp ≥ 0;
6. **Igualdade:** P reproduz o cache de produção da série.

Se G98 vale, R é **candidata a sombra** em s (rótulo máximo; nada é declarado por este estudo). Se não, fica **descritiva**.

**Leitura da escolha (fixada aqui):** se F3 (ou F4) for rejeitada, "a escolha de 2024 informa" em s; senão, "a escolha de 2024 não se distingue de um sorteio na grade" (que pode ainda ganhar de P: regularização genérica).

### Vazamento: testes exigidos antes de qualquer número

Todos vistos primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_ne_regularization.py`:

1. **Envenenamento do futuro no teste.** Num quadro sintético, mudar o `y` das linhas com `target_time` > `obs_cutoff(m)` e todas as features das linhas de dias de emissão posteriores ao mês m não muda as previsões do mês m de um membro com uma combinação regularizada da grade (tolerância zero). Controle vermelho: um walk-forward sem o filtro `target_time ≤ corte` é apanhado.
2. **A escolha só lê emissões de 2024.** Num quadro sintético que vai além de 2025, envenenar o `y` e todas as features de toda linha com dia de emissão ≥ 2024-12-31 (e acrescentar linhas novas) não muda a tabela de CRPS da validação nem a combinação escolhida (tolerância zero). Controle vermelho: uma escolha que pontua dias de emissão até 2025 é apanhada.
3. **O laço da validação é o de produção.** Com `params` vazio e os meses de produção, o laço mês a mês dá o mesmo que `operational_d1.walk_forward`, bit a bit; com uma combinação regularizada, dá outra previsão, igual a si mesma em duas chamadas.
4. **A grade.** 18 combinações distintas, a primeira a de produção (que vira `params` vazio), `subsample_freq` = 1 se e só se `subsample` < 1, nenhuma chave fora das três (e de `subsample_freq`).
5. **O placebo.** O sorteio é o índice `default_rng(98).integers(n)` da lista sem produção e sem R (oráculo literal), determinístico, e nunca devolve a produção nem R.
6. **Oráculo do Holm** com m = 4 (limites inferiores literais, inclusive uma rejeição só no segundo passo) e **oráculo da média de quatro sementes** (valor calculado à mão).

### Família de Holm da promoção (política do ledger, item 6)

R só entra na família de promoção se G98 valer e se vencer P no recorte 2026-01-01..2026-10-12 com IC 95 % de bloco de 7 dias > 0 em CRPS completo **e** em RMSE da mediana. Entrando, o m declarado pelo Tier 1 passa a m + (nº de células que entram); sem isso, fica descritiva e m não muda. Este estudo só relata; quem declara é o Tier 1.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12 (inclusive o G98 e a leitura da escolha); RB, Rh, os recortes por ano e por corte e a definição padrão (descrevem, não decidem); a tabela de 2024 (é seleção, não teste); qualquer variante derivada depois de ver resultado (outra grade, outro eixo, `reg_lambda`, outra janela de validação, escolher em 2025, outras sementes, RB como primário): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda `src/`, `config/`, os workflows, o site, `forecast_daily`, os `_PARAMS`, a receita ou o calibrador de produção, nem nenhum artefato de `data/operational/`. A combinação escolhida vive só no script do estudo. Não declara sombra e não aparece no site, nos endpoints nem em produto nenhum. Não lê o Open-Meteo pela rede.

### Fora do escopo

As usinas (Cacimbas, Malhadinha; têm a sua própria receita escolhida em 2024, `WIND_PARAMS`); folhas, árvores, taxa, parada antecipada e `reg_lambda`; parâmetros diferentes por quantil; bagging como braço primário (é o B da H94); o AIFS e os conjuntos de NWP; a semana e a manhã.

### Leituras que o registro deixa ao código

- O nome dos arquivos de saída (`data/processed/ne_regularization/`) e do `gate.json`.
- A forma exata das tabelas e do relato de custo.

### Como rodar (a criar depois do commit deste registro)

```
NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 <main>/.venv/bin/python scripts/experiments/ne_regularization.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/ne_regularization.py --stage describe` em 2026-10-24. A escolha usa só os dias de emissão de 2024 (≤ 2024-12-30); o teste é o período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do pré-registro (`tests/experiments/test_ne_regularization.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número. Caches de NWP lidos como estão (`NEML_NWP_OFFLINE=1`) e toda conexão de rede recusada. Combinações escritas como (`subsample`; `colsample_bytree`; `min_child_samples`); a de produção é (1,0; 1,0; 20).

### Verificações

- NE eólica: teste com 15414 horas pontuadas em 646 dias de emissão; validação com 5112 horas em 213 dias de emissão (2024-06-01..2024-12-30). P contra o cache de produção: 17622 linhas, 0 faltantes, max |Δ| = 0.00e+00 (**vale**). RB com as quatro sementes idênticas a R: não.
- NE solar: teste com 7738 horas pontuadas em 646 dias de emissão; validação com 2632 horas em 213 dias de emissão (2024-06-01..2024-12-30). P contra o cache de produção: 17622 linhas, 0 faltantes, max |Δ| = 0.00e+00 (**vale**). RB com as quatro sementes idênticas a R: sim.

### A escolha em 2024 (validação; seleção, não teste)

CRPS completo entregue médio (MW) nas mesmas linhas para as 18 combinações, e o ganho contra a de produção.

**NE eólica**

| # | combinação | CRPS 2024 | ganho contra a produção | braço |
|---|---|---|---|---|
| 0 | (1,0; 1,0; 20) | 1137.7 | +0,00 % |  |
| 1 | (1,0; 1,0; 40) | 1142.5 | -0,43 % |  |
| 2 | (1,0; 0,7; 20) | 1115.6 | +1,94 % |  |
| 3 | (1,0; 0,7; 40) | 1100.3 | +3,29 % | **R** |
| 4 | (1,0; 0,5; 20) | 1115.7 | +1,93 % |  |
| 5 | (1,0; 0,5; 40) | 1112.5 | +2,21 % |  |
| 6 | (0,8; 1,0; 20) | 1126.5 | +0,99 % |  |
| 7 | (0,8; 1,0; 40) | 1132.3 | +0,47 % | Rp |
| 8 | (0,8; 0,7; 20) | 1126.3 | +1,00 % |  |
| 9 | (0,8; 0,7; 40) | 1106.9 | +2,71 % |  |
| 10 | (0,8; 0,5; 20) | 1116.8 | +1,84 % | Rh |
| 11 | (0,8; 0,5; 40) | 1113.4 | +2,14 % |  |
| 12 | (0,6; 1,0; 20) | 1121.1 | +1,46 % |  |
| 13 | (0,6; 1,0; 40) | 1134.4 | +0,29 % |  |
| 14 | (0,6; 0,7; 20) | 1117.1 | +1,81 % |  |
| 15 | (0,6; 0,7; 40) | 1116.5 | +1,86 % |  |
| 16 | (0,6; 0,5; 20) | 1116.8 | +1,83 % |  |
| 17 | (0,6; 0,5; 40) | 1120.5 | +1,51 % |  |

**NE solar**

| # | combinação | CRPS 2024 | ganho contra a produção | braço |
|---|---|---|---|---|
| 0 | (1,0; 1,0; 20) | 467.0 | +0,00 % |  |
| 1 | (1,0; 1,0; 40) | 462.0 | +1,07 % | **R** |
| 2 | (1,0; 0,7; 20) | 466.4 | +0,14 % |  |
| 3 | (1,0; 0,7; 40) | 465.6 | +0,30 % |  |
| 4 | (1,0; 0,5; 20) | 468.5 | -0,31 % |  |
| 5 | (1,0; 0,5; 40) | 469.5 | -0,54 % |  |
| 6 | (0,8; 1,0; 20) | 467.6 | -0,12 % |  |
| 7 | (0,8; 1,0; 40) | 470.6 | -0,78 % | Rp |
| 8 | (0,8; 0,7; 20) | 466.8 | +0,05 % |  |
| 9 | (0,8; 0,7; 40) | 468.2 | -0,25 % |  |
| 10 | (0,8; 0,5; 20) | 478.4 | -2,43 % | Rh |
| 11 | (0,8; 0,5; 40) | 468.0 | -0,21 % |  |
| 12 | (0,6; 1,0; 20) | 470.9 | -0,82 % |  |
| 13 | (0,6; 1,0; 40) | 471.6 | -0,98 % |  |
| 14 | (0,6; 0,7; 20) | 462.9 | +0,88 % |  |
| 15 | (0,6; 0,7; 40) | 464.5 | +0,55 % |  |
| 16 | (0,6; 0,5; 20) | 464.0 | +0,64 % |  |
| 17 | (0,6; 0,5; 40) | 464.4 | +0,57 % |  |

### Braços no teste (CRPS completo em MW; RMSE da mediana da grade em MW; cobertura do intervalo entregue)

**NE eólica** (R = (1,0; 0,7; 40), Rp = (0,8; 1,0; 40), Rh = (0,8; 0,5; 20))

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|
| P | 1121.7 | 2106.9 | 0,614 | 0,803 | 5032 | 0,0380 |
| R | 1112.6 | 2073.7 | 0,614 | 0,803 | 5006 | 0,0365 |
| RB | 1101.9 | 2055.5 | 0,615 | 0,803 | 4966 | 0,0379 |
| Rp | 1111.2 | 2080.3 | 0,613 | 0,805 | 4979 | 0,0381 |
| Rh | 1108.1 | 2056.2 | 0,607 | 0,803 | 5040 | 0,0329 |

**NE solar** (R = (1,0; 1,0; 40), Rp = (0,8; 1,0; 40), Rh = (0,8; 0,5; 20))

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|
| P | 495.0 | 937.6 | 0,487 | 0,800 | 2244 | 0,0077 |
| R | 495.3 | 940.1 | 0,488 | 0,800 | 2260 | 0,0067 |
| RB | 495.3 | 940.1 | 0,488 | 0,800 | 2260 | 0,0067 |
| Rp | 496.0 | 940.9 | 0,483 | 0,801 | 2286 | 0,0086 |
| Rh | 496.3 | 940.7 | 0,480 | 0,799 | 2285 | 0,0127 |

### Ganhos de CRPS completo (IC 95 % de bloco de 7 dias; limite inferior no primeiro nível do Holm, 98,75 %) e de RMSE da mediana (IC 95 %)

**NE eólica**

| comparação | CRPS (95 %) | lim. inf. 98,75 % | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2026 |
|---|---|---|---|---|---|---|
| R vs P | +0,81 % [+0,01; +1,63] | -0,24 % | +0,88 % | +0,70 % | +1,57 % [+0,66; +2,47] | +1,77 % |
| R vs Rp | -0,13 % [-1,10; +0,89] | -1,33 % | -0,50 % | +0,38 % | +0,32 % [-0,71; +1,41] | +1,07 % |
| RB vs P | +1,76 % [+1,14; +2,40] | +0,93 % | +1,44 % | +2,21 % | +2,44 % [+1,76; +3,13] | +3,09 % |
| RB vs R | +0,96 % [+0,43; +1,50] | +0,22 % | +0,56 % | +1,52 % | +0,88 % [+0,22; +1,46] | +1,34 % |
| Rh vs P | +1,21 % [+0,20; +2,13] | -0,11 % | +0,48 % | +2,23 % | +2,40 % [+1,32; +3,51] | +3,52 % |
| Rh vs R | +0,40 % [-0,50; +1,23] | -0,75 % | -0,41 % | +1,55 % | +0,85 % [-0,22; +1,80] | +1,78 % |
| Rp vs P | +0,93 % [+0,13; +1,71] | -0,01 % | +1,37 % | +0,32 % | +1,26 % [+0,55; +1,98] | +0,71 % |

**NE solar**

| comparação | CRPS (95 %) | lim. inf. 98,75 % | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2026 |
|---|---|---|---|---|---|---|
| R vs P | -0,05 % [-0,82; +0,75] | -1,11 % | -0,44 % | +0,42 % | -0,26 % [-1,09; +0,67] | +0,02 % |
| R vs Rp | +0,14 % [-0,63; +0,87] | -0,82 % | +0,53 % | -0,36 % | +0,08 % [-0,76; +0,91] | +0,05 % |
| RB vs P | -0,05 % [-0,82; +0,75] | -1,11 % | -0,44 % | +0,42 % | -0,26 % [-1,09; +0,67] | +0,02 % |
| RB vs R | +0,00 % [+0,00; +0,00] | +0,00 % | +0,00 % | +0,00 % | +0,00 % [+0,00; +0,00] | +0,00 % |
| Rh vs P | -0,26 % [-1,38; +0,71] | -1,63 % | -0,65 % | +0,22 % | -0,33 % [-1,54; +0,97] | -0,21 % |
| Rh vs R | -0,21 % [-1,21; +0,72] | -1,52 % | -0,22 % | -0,20 % | -0,06 % [-1,24; +1,10] | -0,23 % |
| Rp vs P | -0,19 % [-1,11; +0,76] | -1,40 % | -0,97 % | +0,77 % | -0,35 % [-1,38; +0,77] | -0,03 % |

### Família F98 (Holm, m = 4, forma de intervalos)

| id | série | comparação | CRPS (95 %) | limites inferiores nos níveis 0,05/4 … 0,05/1 | rejeitada |
|---|---|---|---|---|---|
| F1 | NE eólica | R contra P | +0,81 % [+0,01; +1,63] | -0,24 % / -0,22 % / -0,14 % / +0,01 % | não |
| F2 | NE solar | R contra P | -0,05 % [-0,82; +0,75] | -1,11 % / -1,06 % / -1,02 % / -0,82 % | não |
| F3 | NE eólica | R contra Rp | -0,13 % [-1,10; +0,89] | -1,33 % / -1,29 % / -1,24 % / -1,10 % | não |
| F4 | NE solar | R contra Rp | +0,14 % [-0,63; +0,87] | -0,82 % / -0,76 % / -0,72 % / -0,63 % | não |

- **Leitura da escolha, NE eólica:** a escolha de 2024 não se distingue de um sorteio na grade.
- **Leitura da escolha, NE solar:** a escolha de 2024 não se distingue de um sorteio na grade.

<!-- H98 {"g98": {"ne_eol": false, "ne_sol": false}, "reading": {"ne_eol": "sorteio", "ne_sol": "sorteio"}, "rejected": {"F1": false, "F2": false, "F3": false, "F4": false}} -->

### Portão G98 (R como candidata a sombra)

| item | NE eólica | NE solar |
|---|---|---|
| 1 R ≠ produção e R contra P rejeitada em F98 | não vale | não vale |
| 2 item 6: ganho em 2026 ≥ 0 | vale | vale |
| 3 RMSE da mediana ≥ 0 | vale | não vale |
| 4 cobertura 0,80 ± 0,02 | vale | vale |
| 5 R contra Rp ≥ 0 | não vale | vale |
| 6 P bit a bit com o cache | vale | vale |
| **G98** | **não vale** | **não vale** |

### Família de Holm da promoção (relato)

- NE eólica R: 2026 CRPS +0,70 % [-0,47; +1,89], RMSE +1,77 % [+0,53; +3,14] → não entra na família.
- NE solar R: 2026 CRPS +0,42 % [-0,46; +1,45], RMSE +0,02 % [-0,94; +1,30] → não entra na família.

### Definição padrão (descritiva): NMAE e NRMSE em % da capacidade no momento, contra o ONS

Mediana da grade de cada braço, horas pontuadas em que o ONS existe (solar: `clearsky_ghi` > 0), capacidade ANEEL SIGA do dia-alvo, corte > 1 % da capacidade (`standard_metrics`), IC 95 % de bloco de 7 dias, pontos percentuais.

**NE eólica**

| horas | dias | métrica | P | R | RB | Rp | Rh | prev | prog | R − P | RB − P | R − Rp | P − prev |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| todas | 644 | NMAE | 5,08 [4,85; 5,35] | 5,01 [4,77; 5,27] | 4,97 [4,73; 5,24] | 5,03 [4,80; 5,29] | 4,96 [4,72; 5,24] | 5,71 [5,32; 6,14] | 3,61 [3,42; 3,80] | -0,07 [-0,12; -0,03] | -0,11 [-0,15; -0,08] | -0,01 [-0,07; +0,04] | -0,62 [-1,04; -0,17] |
| todas | 644 | NRMSE | 6,61 [6,30; 6,96] | 6,51 [6,19; 6,86] | 6,45 [6,12; 6,81] | 6,53 [6,23; 6,85] | 6,45 [6,14; 6,82] | 8,12 [7,47; 8,74] | 4,75 [4,49; 4,99] | -0,10 [-0,16; -0,04] | -0,16 [-0,20; -0,11] | -0,02 [-0,08; +0,05] | -1,51 [-2,10; -0,85] |
| com corte | 602 | NMAE | 4,82 [4,56; 5,14] | 4,72 [4,47; 5,03] | 4,69 [4,43; 5,01] | 4,77 [4,51; 5,07] | 4,69 [4,43; 5,02] | 6,31 [5,81; 6,84] | 3,24 [3,07; 3,42] | -0,10 [-0,16; -0,04] | -0,13 [-0,17; -0,09] | -0,05 [-0,11; +0,01] | -1,49 [-1,96; -1,01] |
| com corte | 602 | NRMSE | 6,39 [6,01; 6,78] | 6,24 [5,86; 6,63] | 6,19 [5,81; 6,61] | 6,30 [5,95; 6,67] | 6,20 [5,81; 6,64] | 9,04 [8,34; 9,79] | 4,26 [4,04; 4,51] | -0,15 [-0,22; -0,08] | -0,20 [-0,24; -0,15] | -0,07 [-0,14; +0,01] | -2,66 [-3,30; -2,01] |
| sem corte | 461 | NMAE | 5,64 [5,33; 5,99] | 5,63 [5,29; 5,98] | 5,57 [5,24; 5,92] | 5,56 [5,26; 5,89] | 5,54 [5,20; 5,87] | 4,43 [4,14; 4,69] | 4,40 [4,11; 4,66] | -0,02 [-0,08; +0,05] | -0,07 [-0,13; -0,02] | +0,06 [-0,02; +0,16] | +1,21 [+0,86; +1,61] |
| sem corte | 461 | NRMSE | 7,06 [6,67; 7,47] | 7,05 [6,66; 7,46] | 6,97 [6,59; 7,40] | 6,97 [6,60; 7,37] | 6,96 [6,58; 7,36] | 5,69 [5,29; 6,04] | 5,67 [5,26; 6,02] | -0,01 [-0,10; +0,07] | -0,09 [-0,15; -0,02] | +0,08 [-0,01; +0,18] | +1,37 [+0,95; +1,90] |

**NE solar**

| horas | dias | métrica | P | R | RB | Rp | Rh | prev | prog | R − P | RB − P | R − Rp | P − prev |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| todas | 644 | NMAE | 6,71 [6,41; 7,05] | 6,72 [6,40; 7,07] | 6,72 [6,40; 7,07] | 6,70 [6,35; 7,05] | 6,74 [6,41; 7,07] | 12,67 [11,72; 13,63] | 5,96 [5,70; 6,30] | +0,01 [-0,06; +0,07] | +0,01 [-0,06; +0,07] | +0,03 [-0,04; +0,08] | -5,96 [-6,98; -4,96] |
| todas | 644 | NRMSE | 9,03 [8,58; 9,52] | 9,06 [8,55; 9,59] | 9,06 [8,55; 9,59] | 9,06 [8,55; 9,57] | 9,05 [8,57; 9,55] | 18,22 [16,99; 19,38] | 8,07 [7,68; 8,54] | +0,03 [-0,06; +0,10] | +0,03 [-0,06; +0,10] | -0,00 [-0,09; +0,07] | -9,19 [-10,37; -7,93] |
| com corte | 618 | NMAE | 7,62 [7,23; 8,04] | 7,66 [7,24; 8,10] | 7,66 [7,24; 8,10] | 7,63 [7,20; 8,08] | 7,65 [7,25; 8,07] | 16,17 [15,10; 17,21] | 6,73 [6,38; 7,19] | +0,03 [-0,05; +0,11] | +0,03 [-0,05; +0,11] | +0,03 [-0,05; +0,11] | -8,54 [-9,60; -7,46] |
| com corte | 618 | NRMSE | 9,88 [9,34; 10,47] | 9,95 [9,39; 10,57] | 9,95 [9,39; 10,57] | 9,95 [9,36; 10,58] | 9,92 [9,35; 10,52] | 21,28 [20,04; 22,39] | 8,86 [8,35; 9,45] | +0,07 [-0,03; +0,16] | +0,07 [-0,03; +0,16] | -0,00 [-0,10; +0,09] | -11,40 [-12,54; -10,15] |
| sem corte | 626 | NMAE | 4,45 [3,99; 4,83] | 4,39 [3,97; 4,77] | 4,39 [3,97; 4,77] | 4,37 [3,93; 4,75] | 4,45 [4,04; 4,81] | 3,95 [3,65; 4,26] | 4,02 [3,70; 4,35] | -0,06 [-0,15; +0,05] | -0,06 [-0,15; +0,05] | +0,02 [-0,05; +0,10] | +0,50 [+0,22; +0,73] |
| sem corte | 626 | NRMSE | 6,43 [5,89; 6,85] | 6,30 [5,81; 6,73] | 6,30 [5,81; 6,73] | 6,31 [5,79; 6,72] | 6,41 [5,92; 6,79] | 5,52 [5,15; 5,90] | 5,64 [5,24; 6,05] | -0,13 [-0,27; +0,02] | -0,13 [-0,27; +0,02] | -0,00 [-0,11; +0,12] | +0,91 [+0,50; +1,25] |

### Custo (tempo de treino)

Tempo de parede de cada walk-forward de teste (um ajuste por mês, três boosters em paralelo, `n_jobs` = 1 cada) e da grade inteira de 2024 (18 walk-forwards de 9 ajustes mais a entrega) com `nice -n 15` numa máquina compartilhada; ordem de grandeza, não benchmark. R1..R3 são os membros extras de RB.

| série | braço | ajustes | total (s) | por ajuste (s) |
|---|---|---|---|---|
| NE eólica | grade de 2024 (18 × 9) | 162 | 69 | — |
| NE eólica | P | 25 | 22 | 0.9 |
| NE eólica | R | 25 | 19 | 0.8 |
| NE eólica | Rp | 25 | 22 | 0.9 |
| NE eólica | Rh | 25 | 17 | 0.7 |
| NE eólica | R1 | 25 | 19 | 0.7 |
| NE eólica | R2 | 25 | 19 | 0.8 |
| NE eólica | R3 | 25 | 19 | 0.8 |
| NE solar | grade de 2024 (18 × 9) | 162 | 68 | — |
| NE solar | P | 25 | 19 | 0.8 |
| NE solar | R | 25 | 19 | 0.7 |
| NE solar | Rp | 25 | 19 | 0.8 |
| NE solar | Rh | 25 | 16 | 0.7 |
| NE solar | R1 | 25 | 20 | 0.8 |
| NE solar | R2 | 25 | 19 | 0.8 |
| NE solar | R3 | 25 | 20 | 0.8 |

- NE eólica: carga média (1, 5, 15 min) no início 8.0, 13.7, 12.2 e no fim 7.4, 10.6, 11.1.
- NE solar: carga média (1, 5, 15 min) no início 6.9, 10.2, 11.0 e no fim 9.2, 9.4, 10.4.

### Reprodução

Duas execuções seguidas (`--stage describe`, 2026-10-24 14:28 e 14:37 BRT) dão `gate.json` idêntico em todas as métricas, inclusive a tabela de 2024 e as escolhas (só o tempo de parede e a carga média mudam). P reproduz o cache de produção bit a bit nas duas séries, e o CRPS de P é o mesmo da H94 (1121,7 e 495,0 MW). Os braços da grade passam pelo próprio `operational_d1.walk_forward` (só o `D1QuantileModel` recebe as chaves da combinação; na validação, só o primeiro mês do laço muda para 2024-04) e pela mesma entrega de produção. Uma primeira tentativa parou antes de qualquer número gravado (faltava no worktree o `data/processed/ons_compare_ne/mapping.csv` da definição padrão, ligado depois ao checkout principal, só leitura); a escolha da eólica que ela registrou no log é a mesma.

### Leitura (descritiva, não é veredito)

1. **G98 não vale em nenhuma série; nada vira candidato.** Nenhuma das quatro hipóteses da F98 é rejeitada.
2. **NE eólica: regularizar ajuda, mas um modelo só ganha pouco, e a escolha de 2024 não ganha de um sorteio.** Em 2024, 16 das 17 combinações regularizadas ganham da produção (só (1,0; 1,0; 40) perde, −0,43 %), e a escolhida, (1,0; 0,7; 40), ganha +3,29 %. No teste, R contra P cai para +0,81 % [+0,01; +1,63] (IC 95 %; limite inferior a 98,75 % −0,24 %, não rejeitada), 2025 +0,88 %, 2026 +0,70 %, e o RMSE +1,57 % [+0,66; +2,47]. O placebo Rp (0,8; 1,0; 40), só +0,47 % em 2024, faz +0,93 % no teste: R contra Rp −0,13 % [−1,10; +0,89]. Os três pontos regularizados medidos no teste ficam entre +0,81 % e +1,21 % (R, Rp e Rh +1,21 % [+0,20; +2,13]; os outros 15 não rodaram no teste): os `_PARAMS` parecem sub-regularizar a eólica de forma genérica, mas a ordem dos pontos em 2024 não previu a de 2025–2026.
3. **O ganho grande da H94 na eólica vem da média.** RB (R com quatro sementes) faz +1,76 % [+1,14; +2,40] contra P (limite a 98,75 % +0,93 %) e +0,96 % [+0,43; +1,50] contra R; a B da H94 fez +2,08 %. Descritivo: a média de sementes é uma escolha feita depois de ver a H94, e é outro registro se for testada.
4. **NE solar: a produção já está bem.** A escolha de 2024, (1,0; 1,0; 40), ganhou +1,07 % na validação e faz −0,05 % [−0,82; +0,75] no teste (RMSE −0,26 %); sem amostragem, as quatro sementes dão o mesmo modelo e RB ≡ R. O ponto da H94 (Rh) perde de P em 2024 (−2,43 %) e no teste (−0,26 %), como os membros de bagging da H94 na solar.
5. **O encolhimento da validação** (eólica +3,29 % → +0,81 %, solar +1,07 % → −0,05 %) é do mesmo tamanho do das usinas na H34 (+7,6 % → +2,5 %): escolher o melhor de 18 em 7 meses superestima o ganho, e a validação de 2024 só tem a estação de vento (jun a dez).
6. **Contra o ONS (definição padrão):** eólica, todas as horas, NMAE de R 5,01 % contra 5,08 % de P (−0,07 pp [−0,12; −0,03]); sem corte, R 5,63 % e RB 5,57 % contra P 5,64 % e ONS 4,43 %. Solar, sem corte, R 4,39 % contra P 4,45 % (−0,06 pp [−0,15; +0,05]) e ONS 3,95 %.
7. **Custo:** um ajuste mensal de R custa o mesmo que o de P (cerca de 1 s na eólica e 0,8 s na solar, com 60 features); a grade inteira de 2024 levou 73 a 86 s por série. A carga da máquina subiu até 29 durante a execução (outras frentes rodavam), então esses tempos são só ordem de grandeza.
