# Eólica do NE com os índices da H50 e a regularização R da H98 em média de 8 sementes (H103)

## Pré-registro

Escrito em 2026-10-24 **antes** de qualquer código de estudo e de qualquer número desta hipótese. Antes do congelamento só se fez leitura de código e de documentos: `scripts/experiments/ne_points_reg.py` (H101) e os módulos que ele reusa, e `docs/results/ne_points_reg.md`. **Parte do braço primário já foi vista**, e isso é declarado: na H101, R com as sementes 0, 1, 2 e 3 sobre A deu +1,10 %, +0,80 %, +2,01 % e +1,68 % de CRPS completo contra A, e a média dessas 4 sementes (AB da H101) +2,22 % [+1,37; +3,10], com 2026 +1,21 % [+0,02; +2,40]. As sementes 4 a 7 e o ponto sorteado Rp com mais de uma semente nunca foram ajustados. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo, com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** com a linha do ledger (item 7), antes do código. Regra do sha256 do texto: da linha `## Pré-registro` até a linha anterior à primeira linha que começa por `## Resultado` ou por `## Desvio do pré-registro` (ou o fim do arquivo), sem as quebras de linha finais (`algo_gate.prereg_sha`).

O estudo tem uma só parte, **H103a**, retrospectiva e de desenvolvimento, que decide só se a variante vira **candidata a sombra**. Este estudo não declara nada.

### Origem da hipótese

A H101 passou, mas frágil: o ganho de R sobre A dependia da semente (com a semente 1 o portão não valeria), e a média de sementes ganhou de R sozinho. A leitura da H101 indicou este registro: tirar a loteria da semente **por desenho**, com um conjunto de sementes fixado antes, e testar de novo a escolha da regularização contra o sorteio com o mesmo conjunto. O período foi usado por H50, H97, H98, H100 e H101, e metade das sementes já foi vista; o portão G103 é **necessário, nunca suficiente**.

### Hipótese

Na eólica do NE, a média dos quantis do LightGBM da receita A (produção + os 9 índices da H50) com a regularização R da H98 em **8 sementes fixas** reduz o CRPS completo da D+1 contra A, e contra a mesma média com o ponto sorteado Rp.

### Série

`ne_eol`, alvo D+1 00 a 23 h, emissão em D 13:00 BRT, tudo em UTC−3. Célula única: **m = 1**, IC de 95 %.

### Receita (tudo reusado, nada reescrito)

- **Quadro dos pontos e A:** os da H50 (`ne_wind_union.points_frame`), como na H101.
- **R e Rp:** os da H101 (`ne_points_reg.R_PARAMS` = {`colsample_bytree` 0,7, `min_child_samples` 40}; `ne_points_reg.RP_PARAMS` = {`subsample` 0,8, `subsample_freq` 1, `min_child_samples` 40}), fixos.
- **Sementes:** `random_state` ∈ {0, 1, 2, 3, 4, 5, 6, 7}, fixadas aqui; cada membro é `ne_ensemble_control.walk_forward_with` (o walk-forward de produção com os parâmetros); a média é `ne_per_nwp.combine` com pesos 1/8 (média dos quantis brutos por nível, depois ordenados), antes do calibrador.
- **Entrega:** a de produção (`ne_ifs_ens.deliver`: `mondrian_median_aci`, recorte em [0, capacidade SIGA]).
- **Sem rede:** `NEML_NWP_OFFLINE=1`, `ne_solar_ens.offline` e `standard_metrics._forbid_network`.

Parâmetros livres escolhidos com dados neste estudo: **0**.

### Braços

- **P** = produção (alinhamento e descritivas; reproduz o cache bit a bit).
- **A** = a receita da H50 (`ne_points`); reproduz `operational_d1_preds_points_A.parquet` bit a bit, senão o estudo para.
- **AB8** = a média de A com R nas 8 sementes (o braço **primário**).
- **ABp8** (placebo da escolha) = a média de A com Rp nas mesmas 8 sementes.
- **AR0** (descritivo) = o membro de semente 0 de AB8 (o AR da H101, que tem de ser reproduzido bit a bit: conferência de igualdade com o `arm_AR.parquet` da H101, se estiver em cache).

### H103a: retrospectiva (desenvolvimento, sem veredito)

#### Janela, linhas e métricas

Dias de emissão **2025-01-01..2026-10-12**; linhas pontuadas: as que todos os braços entregam com realizado, q50, intervalo e grade densa finitos (`ne_wind_union.align`).

- **Primária:** ganho relativo do **CRPS completo** de AB8 contra A, IC 95 % de bloco móvel de 7 dias (`algo_gate.block_skill_ci`, 1000 sorteios, semente 0).
- **Secundárias:** AB8 contra ABp8; RMSE do q50 de AB8 contra A; por ano; cobertura do intervalo entregue de 80 %; P(y ≤ q50); desvio máximo do PIT de 10 classes.
- **Descritivas (não decidem):** o ganho de cada membro de AB8 contra A (a dispersão entre sementes); a média das sementes 0..3 e a das sementes 4..7 contra A, separadas (a metade nova, nunca vista, contra a metade vista); ABp8 contra A; AB8 contra AR0; o **custo**: tempo de parede de cada walk-forward (P, A e cada membro), com o load médio no início e no fim, numa máquina compartilhada, com `nice -n 15` (ordem de grandeza, não benchmark); NMAE e NRMSE do q50 de P, A e AB8 e do `val_programado` do ONS em % da capacidade SIGA da data-alvo, em todas as horas e por estado de corte, pelas funções de `standard_metrics.py`, com IC 95 % das diferenças AB8 − A e AB8 − ONS (o `val_programado` sai ~7 h depois da emissão; o estado de corte é o realizado do dia-alvo).

#### Portão G103 (vira candidata a sombra?)

Calculado por `scripts/experiments/ne_points_reg_bag.py --stage describe`, a criar depois do commit deste registro. Vale se, ao mesmo tempo:

1. **CRPS completo:** ganho de AB8 contra A com limite inferior do IC 95 % > 0;
2. **Escolha:** ganho de CRPS completo de AB8 contra ABp8 com limite inferior do IC 95 % > 0;
3. **2026 (item 6 da política):** estimativa pontual do ganho de CRPS de AB8 contra A em 2026-01-01..2026-10-12 ≥ 0 (o IC é reportado);
4. **RMSE do q50:** ganho pontual de AB8 contra A ≥ 0;
5. **Calibração:** cobertura do intervalo entregue de 80 % de AB8 em **0,80 ± 0,02** e desvio máximo do PIT de AB8 ≤ o de A + 0,01;
6. **Sementes:** os 8 membros de AB8 não são todos idênticos (senão a média não existe);
7. **Igualdade:** P e A reproduzem as gravações bit a bit.

Se G103 vale, a variante é **candidata a sombra** `ne_points_reg_bag` (rótulo máximo; declarar é decisão do Tier 1, que também pesa o custo de 8 ajustes por mês). Se não vale, fica **descritiva**. O resultado é gravado na seção "Resultado" por commit, antes de qualquer declaração.

### Testes exigidos antes de qualquer número

Todos vistos primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_ne_points_reg_bag.py`:

1. **Envenenamento do futuro, tolerância zero.** Corromper o realizado, o NWP e os índices de dias posteriores ao corte de produção do primeiro dia D de um mês deixa os quantis de AB8 (brutos, intervalo e grade densa) de todos os dias de emissão até D **idênticos**; corromper a partir de D−2 os muda.
2. **As sementes e os parâmetros.** AB8 é a média com pesos 1/8 dos 8 membros de R com `random_state` 0..7, ABp8 a dos 8 de Rp; o membro de semente 0 de AB8 é o AR da H101 bit a bit; uma versão com as 8 sementes iguais é apanhada pelo item 6 do portão.
3. **Os modelos não veem o mês pontuado** e **a produção fica intacta:** nenhum ajuste vê alvo do mês pontuado; P é `operational_d1.walk_forward` bit a bit; o modelo de produção é restaurado depois de cada membro.

### Família de Holm da promoção (política do ledger, item 6)

A incumbente equivalente é a sombra **`ne_points`** (A). AB8 só entraria na família de promoção se G103 valesse **e** vencesse A em 2026-01-01..2026-10-12 com IC 95 % > 0 em CRPS completo **e** em RMSE do q50. Relatado, não declarado.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12, inclusive o G103; os descritivos; qualquer variante derivada depois de ver o resultado (outro número de sementes, outra regularização, outra forma de média, o plano junto): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda `src/`, `config/`, workflows, a emissão ou o site. Não declara sombra. Não baixa dado nem acessa a rede. Não reajusta nada depois de ver resultado.

### Como rodar (a criar depois do commit deste registro)

```
NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 python scripts/experiments/ne_points_reg_bag.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/ne_points_reg_bag.py --stage describe` em 2026-10-24. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a variante vira candidata a sombra (portão G103), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do pré-registro (`tests/experiments/test_ne_points_reg_bag.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número.

### Verificações

- **Igualdade:** P contra o cache de produção 17622 linhas, |Δ| máx. 0.00e+00; A contra `operational_d1_preds_points_A.parquet` 17622 linhas, |Δ| máx. 0.00e+00 → reproduzem. AR0 contra o AR gravado pela H101: 17622 linhas, |Δ| máx. 0.00e+00 (igual).
- Horas pontuadas: 15414 em 646 dias (2025-01-01..2026-10-11). Membros idênticos: AB8 não, ABp8 não.

### Braços

| braço | CRPS (MW) | RMSE q50 (MW) | cobertura 80 % | largura (MW) | P(y ≤ q50) | PIT |
|---|---|---|---|---|---|---|
| P | 1121.7 | 2106.9 | 0.803 | 5032 | 0.614 | 0.0380 |
| A | 994.4 | 1918.0 | 0.799 | 4376 | 0.623 | 0.0408 |
| AB8 | 973.1 | 1862.6 | 0.797 | 4315 | 0.617 | 0.0399 |
| ABp8 | 983.3 | 1895.4 | 0.797 | 4301 | 0.628 | 0.0401 |
| AR0 | 983.4 | 1878.2 | 0.798 | 4373 | 0.616 | 0.0375 |

| comparação | CRPS (IC 95 %) | RMSE q50 | CRPS 2025 | CRPS 2026 |
|---|---|---|---|---|
| AB8 vs A | +2.14 % [+1.35; +2.96] | +2.89 % [+1.92; +4.00] | +2.84 % [+1.76; +3.90] | +1.13 % [-0.00; +2.25] |
| AB8 vs ABp8 | +1.03 % [+0.59; +1.59] | +1.73 % [+1.18; +2.48] | +1.60 % [+0.86; +2.31] | +0.21 % [-0.42; +1.03] |
| ABp8 vs A | +1.12 % [+0.47; +1.72] | +1.17 % [+0.44; +1.93] | +1.25 % [+0.55; +1.98] | +0.92 % [-0.17; +1.90] |
| AB8 vs AR0 | +1.05 % [+0.56; +1.61] | +0.83 % [+0.30; +1.48] | +1.04 % [+0.38; +1.68] | +1.06 % [+0.29; +2.03] |
| AR0 vs A | +1.10 % [+0.16; +1.98] | +2.07 % [+0.94; +3.29] | +1.81 % [+0.72; +3.04] | +0.07 % [-1.48; +1.52] |
| A vs P | +11.35 % [+6.12; +15.47] | +8.97 % [+3.04; +13.93] | +10.56 % [+2.75; +16.77] | +12.47 % [+7.18; +17.42] |
| AB8 vs P | +13.25 % [+8.10; +17.17] | +11.59 % [+5.62; +16.45] | +13.10 % [+5.46; +19.22] | +13.46 % [+8.41; +17.97] |

Cada semente de R e as duas metades da média contra A (CRPS completo, IC 95 %; descritivo; as sementes 0..3 foram vistas na H101): AB_0_3 +2.22 % [+1.37; +3.10]; AB_4_7 +1.75 % [+0.95; +2.54]; AR0 +1.10 % [+0.16; +1.98]; AR1 +0.80 % [-0.12; +1.89]; AR2 +2.01 % [+1.02; +3.02]; AR3 +1.68 % [+0.74; +2.67]; AR4 +1.21 % [+0.23; +2.08]; AR5 +0.77 % [-0.19; +1.70]; AR6 +0.55 % [-0.50; +1.54]; AR7 +1.08 % [+0.17; +2.07].

### Portão G103

1 AB8 contra A com IC 95 % > 0 vale; 2 AB8 contra ABp8 com IC 95 % > 0 vale; 3 2026 contra A pontual ≥ 0 vale; 4 RMSE do q50 contra A ≥ 0 vale; 5 cobertura 0,80 ± 0,02 e PIT ≤ A + 0,01 vale; 6 sementes não idênticas vale; 7 igualdade (P e A) vale.

**Resultado de G103:** **vale**: AB8 é **candidata a sombra** `ne_points_reg_bag` (declarar é decisão do Tier 1, que pesa também o custo).

<!-- G103 {"family": false, "holds": true, "items": {"1_crps": true, "2_choice": true, "3_2026": true, "4_rmse": true, "5_calib": true, "6_seeds": true, "7_equality": true}} -->

### Checagem do item 6 da política (contra a `ne_points`, A)

Recorte 2026-01-01..2026-10-12 (281 dias): AB8 contra A CRPS +1.13 % [-0.00; +2.25], RMSE +1.46 % [+0.13; +2.82] → não entra na família.

### Custo (descritivo, `nice -n 15` numa máquina compartilhada; ordem de grandeza, não benchmark)

Tempo de parede do walk-forward inteiro (25 refits mensais): P 21 s, A 25 s; membros de AB8 21, 22, 22, 22, 22, 22, 22, 22 s (soma 173 s, 6.9× A); membros de ABp8 25, 25, 25, 25, 24, 24, 24, 24 s (soma 196 s). Por refit mensal, AB8 custa ~7 s contra ~1.0 s de A. Load médio de 1 / 5 / 15 min: início [4.71, 6.1, 5.71], fim [5.21, 5.94, 5.84].

### Métricas padrão contra o ONS (descritivas, `standard_metrics.py`)

NMAE e NRMSE do q50 em % da capacidade SIGA da data-alvo; corte = corte do NE > 1 % da capacidade (o realizado do dia-alvo, estratificação depois do fato); diferenças em pontos percentuais com IC 95 % de bloco de 7 dias (positivo = AB8 erra mais). O `val_programado` sai ~7 h depois da emissão das 13:00.

| horas | n horas (dias) | NMAE P | NMAE A | NMAE AB8 | NMAE ONS prog | AB8 − A | AB8 − ONS | NRMSE AB8 | NRMSE ONS |
|---|---|---|---|---|---|---|---|---|---|
| todas | 15366 (644) | 5.08 % | 4.57 % | 4.44 % | 3.61 % | -0.14 pp [-0.18; -0.09] | +0.83 pp [+0.54; +1.18] | 5.85 % | 4.75 % |
| com corte | 10440 (602) | 4.82 % | 4.71 % | 4.57 % | 3.24 % | -0.14 pp [-0.19; -0.09] | +1.33 pp [+0.97; +1.76] | 6.12 % | 4.26 % |
| sem corte | 4926 (461) | 5.64 % | 4.30 % | 4.16 % | 4.40 % | -0.13 pp [-0.21; -0.07] | -0.24 pp [-0.48; +0.02] | 5.23 % | 5.67 % |

## Desvio do pré-registro

Escrito em 2026-10-24, **antes** de qualquer número do portão (o código e os testes só rodaram no mundo sintético da H82 com o índice sintético da H100), no mesmo commit do código. A seção "## Pré-registro" não muda (sha256 `3345abeb9541…9c3b8d`). São leituras que o texto deixou ao código; nenhuma muda o método, as métricas, os braços ou o portão.

1. **Membros.** Cada membro é `ne_ensemble_control.walk_forward_with(quadro dos pontos, features de A, {**R ou Rp, "random_state": k})`; AB8 e ABp8 são `ne_per_nwp.combine` dos quantis brutos com pesos 1/8. Nos testes sintéticos o conjunto de sementes é trocado por 3 sementes (velocidade); o teste 0 confere que o registrado são as 8 (0..7).
2. **Metades.** "Sementes 0..3" e "4..7" são separadas pelo valor da semente (a metade vista na H101 e a nova), cada uma com a sua média e a entrega de produção.
3. **AR0 contra a H101.** O membro de semente 0 entregue é comparado com `data/processed/ne_points_reg/arm_AR.parquet` (a saída local da H101) em q0.1/q0.5/q0.9/`conf_lo`/`conf_hi`; é conferência, não item do portão.
4. **Custo.** `time.perf_counter` em volta de cada walk-forward inteiro (os 25 refits mensais de 2024-10 a 2026-10), mais o load médio no início e no fim; a primeira passada de P e A (a igualdade) não conta no custo, a segunda sim.
5. **Linhas, métricas padrão e item 6.** As da H101 (`ne_wind_union.align`, `ne_wind_points_plan.standard` com os braços P, A, AB8).

## Leitura do resultado (2026-10-24, depois do número)

Descritiva; não muda o método nem o portão.

1. **Determinismo contra uma execução anterior.** Uma segunda execução (17:14–17:22 BRT) gravou os 10 arquivos de braços e grades byte a byte iguais aos da primeira (17:05–17:14), com os mesmos `results` e o mesmo veredito no `gate.json` (só o custo medido e o load mudam).
2. **G103 vale; metade do ganho é média de sementes, metade é R.** AB8 contra A +2,14 % [+1,35; +2,96]. Decomposição: um membro sozinho de R ganha de A em média ~+1,15 % (AR0 +1,10 %; os oito de +0,55 % a +2,01 %), e a média de 8 acrescenta +1,05 % sobre o membro de semente 0. ABp8, a mesma média com o ponto sorteado, ganha de A +1,12 % [+0,47; +1,72]. Não existe uma média de sementes de A puro: com `colsample_bytree` = `subsample` = 1 o LightGBM de produção não depende da semente, então ABp8 é o controle de média de sementes com a menor perturbação possível. AB8 contra ABp8 (+1,03 % [+0,59; +1,59]) compara `colsample_bytree` 0,7 com `subsample` 0,8 nas mesmas 8 sementes e no mesmo `min_child_samples` 40; não compara "R contra nada".
3. **Em 2026 a escolha do parâmetro some, e o ganho é quase todo da média.** AB8 contra ABp8 em 2026 +0,21 % [−0,42; +1,03]; ABp8 contra A +0,92 %, AB8 contra A +1,13 %. O item 2 do portão vale pelo período inteiro, apoiado em 2025.
4. **A família de promoção falha por um triz.** AB8 contra A em 2026: +1,131 % [**−0,001**; +2,254] (limite inferior −0,0005 % do CRPS), RMSE +1,46 % [+0,13; +2,82]. Não entra na família; a incumbente é a `ne_points` (A), e AB8 competiria com a própria sombra de que deriva.
5. **A metade nova de sementes (conferência depois do número, descritiva).** Contra A, CRPS completo: sementes 0..3 (vistas na H101) +2,221 % [+1,372; +3,101], 2025 +2,925 %, 2026 +1,206 % [+0,015; +2,405]; sementes 4..7 (novas) +1,753 % [+0,950; +2,537], 2025 +2,440 %, 2026 +0,764 % [−0,407; +1,912]. A metade nova sustenta o período inteiro, mas não 2026. Script fora do repositório (scratchpad da sessão), com as funções do estudo.
6. **Custo.** ~7 s por refit mensal contra ~1,1 s de A (6,6×; 8 ajustes de 3 boosters por mês), desprezível em tempo absoluto; mas uma sombra teria 8 modelos por refit para guardar, conferir e reverter, e `scripts/rollback_model.py` teria de tratar os 8 arquivos (não conferido aqui).
7. **Contra o ONS.** AB8 erra mais que o `val_programado` em todas as horas (+0,83 pp de NMAE) e com corte (4,57 % contra 3,24 %); sem corte empata (−0,24 pp [−0,48; +0,02]).
8. **Revisão independente (fable-advisor, 2026-10-24).** Sem vazamento; a média dos quantis brutos antes do calibrador (Vincentização, `ne_per_nwp.combine`) é a operação certa, e o calibrador de cada braço corrige a faixa mais estreita (cobertura 0,797). As leituras 2 a 6 vêm dela.

## Declaração da sombra (2026-10-24)

**Autorização.** O usuário pediu a recomendação ("voce recomenda declarar ou nao?"); a recomendação foi "declarar, descritiva, depois de resolver os 8 modelos por mês", e a resposta foi: "entao faz do jeito que voce disse". A autorização cobre **preparar** a declaração numa branch para a revisão dele, sem push e sem mudar a produção; vale só para a sombra `ne_points_reg_bag`: nada muda no que é servido (site, digest, placar público, endpoints), nem na emissão, na receita ou no calibrador de produção, nem na `ne_points`.

**O que o pré-registro decidiu, e é seguido.** A variante é o braço AB8 (a receita da `ne_points` com a regularização R da H98 nas 8 sementes 0..7, a média dos quantis dos membros), na série `ne_eol`; G103 valeu (7 de 7), mas a checagem do item 6 contra a `ne_points` não valeu (2026-01-01..2026-10-12: CRPS +1,131 % [−0,001; +2,254]), então `family = false` e **m continua 11**. Nada do período 2025-01-01..2026-10-12 tem poder de veredito.

**Registro prospectivo (H103b), escrito antes de qualquer emissão.** O pré-registro não fixou as leituras abaixo; ficam fixadas aqui, antes de qualquer número prospectivo:

- `config/shadow.toml`: `name = "ne_points_reg_bag"`, `scope = "ne"`, `techs = ["eol"]`, **`start = "2026-10-26"`**, `status = "active"`, `family = false`, `primary = "crps"`, **`versus = "ne_points"`**. Se o commit que declara entrar na `main` depois de 2026-10-25, o `start` passa para o dia seguinte a ele, por commit, antes do primeiro dia.
- **Células (descritivas, fora do Holm):** a variante contra a **produção** (CRPS completo de 99 níveis, a primária do protocolo e do G103) e a variante contra a **`ne_points`** (`versus`: a pergunta que importa, se a média vence a sombra de que deriva). DM-HLN sobre a perda diária, n ≥ 90 dias de emissão prospectivos; sem p-valor de promoção (`family = false`).
- **Receita ao vivo, a do braço AB8:** o quadro da `ne_points` (as features de produção e os 9 índices dos 18 pontos, da mesma busca ao vivo: os pontos são buscados **uma vez** para as duas sombras, `wanted_points` é um conjunto), o artefato `eol_points_reg_bag` (o membro de semente 0, com os boosters das sementes 1..7 em `meta["bag_members"]`; `shadow.BagModel` serve a média com pesos 1/8, cada linha ordenada, `ne_per_nwp.combine`), o calibrador de produção (`mondrian_median_aci`) sobre a semente walk-forward da própria média (`eol_points_reg_bag_seed.parquet`, dias de emissão 2024-10-01..2026-10-18, cortada antes do `start`) mais os logs próprios; recorte em [0, capacidade]. Sem uma rodada dos pontos ou com buraco, não emite (como a `ne_points`), nunca preenchida depois.
- **Refit mensal:** `scripts/train_shadow.py --variant ne_points_reg_bag`, os 8 ajustes do mês (o `fit_month_model` de produção com R e `random_state` = semente), **sem portão de promoção** (o portão carregaria o artefato ativo como um modelo só, o membro de semente 0, não a média servida); um refit ruim é apanhado por `assert_nwp_complete`, pela reemissão e pelo placar. Tem um passo próprio no `.github/workflows/refit-monthly.yml` (abaixo, "Decisões do usuário"); sem ele o artefato de 2026-10 (treinado até 2026-09-30) só gera aviso em novembro e é recusado pela checagem de idade a partir de 2026-12-01, quando a sombra para (`operational_d1.check_model_age`).

**Conferências antes da declaração.**

1. **O artefato reproduz o AB8 da H103.** Com o artefato de 2026-10 (`eol_points_reg_bag`, sha256 `b222efb4b030…`, 69 features, treinado por `train_shadow.publish` no quadro do refit, offline, conexões recusadas, ~3 min com `nice -n 15`), aplicado às linhas de outubro do quadro da própria H103: o membro de semente 0 sozinho bate com o AR0 gravado pela H103 com **diferença 0,0**; a média bate com o AB8 da H103 até **3,6e-12 MW** (264 horas). A diferença é só de ordem de soma do BLAS: a mesma função (`ne_per_nwp.combine`) sobre os **mesmos** 8 membros dá 3,6e-12 MW de diferença entre um vetor de 264 linhas e o mesmo dentro de um de 17 688 (conferido); a emissão e a reemissão de um dia têm sempre as mesmas 24 linhas, e a reemissão bit a bit passa (teste).
2. **A semente.** A semente (o walk-forward da média sobre o quadro do refit) bate com o AB8 da H103 nas linhas em comum até ~1e-12 MW em 2024-10..2026-09 e difere em outubro de 2026 em até 217 MW, pelas features defasadas do realizado (uma série do ONS revista em outubro, a mesma diferença que a `ne_ens_mos` registrou).
3. **Testes** (`tests/scripts/test_shadow_points_bag.py`, 16, mutantes vistos vermelhos): a média é a operação da H103; um membro é o `walk_forward_with` da H103 com R e a sua semente; o artefato volta como a mesma média; um artefato sem média é servido como está; a semente é o walk-forward da média cortado antes do `start` (com `start` no meio do mês); a emissão serve a média ao lado da produção e da `ne_points` a partir do mesmo snapshot; os 18 pontos são buscados uma vez; o log é gravado uma vez; com a média funcionando, ausente ou corrompida, a produção e o log da `ne_points` ficam bit a bit iguais aos de sem ela (a média quebrada só avisa); a reemissão é bit a bit, inclusive pelo sha no arquivo; um controle vermelho que serve só o membro de semente 0 reprova a reemissão. Os testes do placar passam de 17 a 19 células com a família em 11.

**Custo declarado.** Por refit mensal, 8 ajustes (~7 s contra ~1,1 s da `ne_points`, 6,6×) e um artefato de **7,4 MB** comprimido (os outros têm ~0,9 MB) gravado duas vezes no git a cada refit (o ativo e o arquivo), ~15 MB por mês no histórico do repositório. `scripts/rollback_model.py` não trata nenhuma sombra hoje; a reemissão acha o artefato antigo pelo sha no arquivo, como as outras.

**Decisões do usuário (2026-10-24).** Perguntado sobre as três pendências (o passo do refit no workflow, o custo no git e a data de início), o usuário respondeu à recomendação do orquestrador com: "gostei, aplique essas opnioes". Ficou assim: (1) o passo `Refit shadow ne_points_reg_bag` entra no `.github/workflows/refit-monthly.yml`, depois do descarte da `ne_points` (o glob `*eol_points*` dele casa também com os arquivos da média) e só quando o refit da `ne_points` deu certo (a média lê o cache de índices que ele sincroniza), com `continue-on-error`, descarte só dos próprios arquivos e alerta, sem `--force-promote` (não há portão); (2) o custo no git é aceito até a leitura de janeiro: o ativo e o arquivo são o mesmo blob, ~7,4 MB por refit, ~30 MB até a leitura (o `.git` tem ~200 MB), e a decisão de manter, guardar fora do git ou aposentar fica para a leitura; (3) o `start` fica 2026-10-26 com o merge em 2026-10-25; se o merge atrasar, o `start` passa ao dia seguinte ao merge, por commit, antes do primeiro dia. Revisão independente (fable-advisor, 2026-10-24): sem defeito que toque a produção; o isolamento de falha, a reemissão pelo sha e a média foram conferidos.
