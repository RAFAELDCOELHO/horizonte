# Eólicas das usinas com a curva de potência membro a membro do IFS ENS e o peso da mistura escolhido antes de 2025 (H99)

## Pré-registro

Escrito em 2026-10-24 **antes** de qualquer código de estudo e de qualquer número desta hipótese. Antes do congelamento só se fez leitura de código e de documentos: `docs/results/plants_ifs_ens.md` (H86, com o resultado), `scripts/experiments/plants_ifs_ens.py`, `scripts/experiments/plants_obs_wind.py` (`walk_forward`, `cached_members`, `reproduces_caches`), `scripts/plants_d1.py` (`mix_with_members`, `apply_bias`, `recipe`), `src/models/d1_ensemble.py` (`mix_rows`, `BLEND_W` = 0,8, o peso da média dos membros), `scripts/experiments/recency_weights.py` (`deliver_plant`) e `scripts/experiments/ne_ens_members.py` (H90). **Nenhum dado** de `data/raw/ifs_ens_plants/` foi aberto nesta sessão, nenhuma curva foi ajustada nas usinas, nenhuma mistura com outro peso foi calculada e nenhum número de nenhum braço abaixo existe. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo, com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** com a linha do ledger (item 7), antes do código. Regra do sha256 do texto: da linha `## Pré-registro` até a linha anterior à primeira linha que começa por `## Resultado` ou por `## Desvio do pré-registro` (ou o fim do arquivo), sem as quebras de linha finais (`algo_gate.prereg_sha`).

O estudo tem uma só parte, **H99a**, retrospectiva e de desenvolvimento, que decide só se a variante vira **candidata a sombra** na Cacimbas. Este estudo não declara nada.

### Origem da hipótese, e o que ela já viu

- **H90** (`ne_ens_members.md`), eólica agregada do NE: a curva de potência membro a membro do IFS ENS (5 colunas `mos_*`) somada aos momentos do vento ganhou +3,20 % de CRPS completo sobre os momentos sozinhos e +2,48 % sobre o placebo.
- **H86** (`plants_ifs_ens.md`), Cacimbas e Malhadinha, o mesmo ensemble no ponto de grade das usinas (as duas no mesmo ponto, −4,00; −41,00): os 4 momentos do vento só no LightGBM. O LightGBM sozinho ganhou +1,14 % [+0,48; +1,77] na Cacimbas, mas a saída **entregue** só +0,25 % [+0,11; +0,40], porque a mistura de produção dá peso 0,2 ao LightGBM e 0,8 à média dos membros (AnEn, N-HiTS, TFT). A leitura da H86 disse que o caminho passaria pelos membros neurais ou pelo peso da mistura, e que a estimativa a priori de um registro desses deveria ser o +1 % do LightGBM sozinho, não mais.

Esta hipótese é esse registro. Ela nasce de resultados vistos (H86 e H90); o portão G99 é **necessário, nunca suficiente**.

### Como a diluição é tratada (decidido aqui, antes de qualquer número)

As duas saídas possíveis eram (a) um braço entregue com o peso da mistura escolhido em dado anterior a 2025 e (b) as colunas também nos membros neurais. **Escolhida: (a).** Justificativa:

- **(b) é outro modelo e é caro.** As covariáveis dos membros neurais são uma lista fixa (`d1_ensemble.NN_COV`), e pôr colunas nelas muda a arquitetura deles. Retreinar mês a mês dois membros neurais, com 3 sementes cada, nas duas usinas, levaria horas de CPU numa máquina que roda a emissão de produção e outros estudos.
- **(a) mexe num só escalar, fora do período de desenvolvimento, com a mesma regra para todos os braços.** O peso dos membros, `w`, é escolhido numa grade fixa só com as previsões fora da amostra de **2024-10-01..2024-12-31** (o trimestre de aquecimento do conformal, que nunca é pontuado). A mesma regra escolhe o peso da referência sem as colunas, o da variante e o do placebo; assim, o ganho do reajuste do peso não é creditado às colunas.
- **A regra de escolha**, fixada aqui: `w` ∈ {0,0; 0,1; …; 1,0}, a que minimiza a perda pinball média dos três quantis (q0.1, q0.5, q0.9) da mistura já com o viés de 14 dias (antes do calibrador), nas horas com realizado dos dias de emissão de 2024-10-01 a 2024-12-31. Empate: o valor mais perto de 0,8 (o de produção), depois o menor. A escolha é feita **por usina e por braço**, uma vez, e vale para todo o período pontuado. Parâmetros escolhidos com dados: **1 por braço e usina** (o `w`), todos fora do período de desenvolvimento.

### Hipótese

Na Cacimbas, acrescentar ao LightGBM da receita de produção os 4 momentos do vento da H86 e as 5 colunas `mos_*` da curva de potência membro a membro no ponto da usina, e misturar com os membros com o peso escolhido antes de 2025, reduz o CRPS completo da previsão entregue da D+1 contra a mesma receita sem as colunas (com o seu peso escolhido pela mesma regra) e contra a produção, sem que o ganho venha de colunas quaisquer (placebo) e sem piorar a Malhadinha.

### Séries

`cacimbas` (usina prioritária; **única célula decisiva**, m = 1, IC de 95 %) e `malhadinha` (**controle**: nunca pode piorar). Emissão em D 13:00 BRT, alvo D+1 00 a 23 h, tudo em UTC−3.

### Dados e colunas

- **Ensemble:** os arquivos já gravados pela H86 em `data/raw/ifs_ens_plants/runs/` (o ponto de grade das usinas), lidos como na H86 (`plants_ifs_ens.plant_features`: corrida das 00 UTC de D, prazos 27..51 h, velocidade de cada membro e interpolação no tempo membro a membro). Nada é baixado; a rede é recusada.
- **Os 4 momentos:** `ens_mean`, `ens_p10`, `ens_p90`, `ens_sd` da H86, sem mudança.
- **A curva de potência por usina:** `ne_ens_members.month_columns` (a da H90: o mesmo LightGBM de regressão, os mesmos parâmetros, `min_child_samples` = 500, refeita para cada mês M com as linhas de treino do mês e ajuste cruzado em 5 blocos contíguos), com **um sítio**, o ponto da usina: entrada (vento do membro, hora-alvo), restrição monótona `[+1, 0]` (não decrescente no vento, livre na hora); rótulo `y / capacidade` com `capacity_mw` de `config/plants.toml`, recortado em [0, 1]. A curva é de cada usina (as entradas são as mesmas nas duas, os rótulos não).
- **As 5 colunas `mos_*`:** média, p10, p50, p90 e desvio-padrão dos 51 valores da curva, como na H90.
- **Receita, fora as colunas e o peso:** a de produção das usinas (`plants_d1.recipe`: `WIND_PARAMS`, parada antecipada, viés de 14 dias, mistura com os membros do cache de produção `plants_obs_wind.cached_members`, que recusa treinar, calibrador `mondrian_median_aci`, recorte em [0, capacidade]). As colunas entram **só no LightGBM**; os membros ficam inalterados.
- **Início do treino:** como na H86, todo braço sem as colunas que serve de referência das colunas, e todo braço com elas, treina desde **2024-04-01** (o ensemble começa ali); a produção exata treina desde 2024-03-01.

### Braços (por usina)

- **P** = produção exata (treino desde 2024-03-01, `w` = 0,8). Tem de reproduzir os caches de produção (`plants_obs_wind.reproduces_caches`), senão o estudo para.
- **P4w** = a receita de produção, sem colunas, treino desde 2024-04-01, com o `w` escolhido pela regra. Referência das colunas.
- **EGw** = P4w + os 4 momentos + as 5 `mos_*` no LightGBM, com o seu `w` escolhido pela regra (o braço **primário**).
- **EGwp** (placebo) = EGw com as 5 `mos_*` permutadas entre dias de emissão dentro de cada mês-calendário (`sol_twostage.placebo_days`, semente 0, as 24 horas e as 5 colunas de um dia juntas, no quadro de cada mês), com o seu `w` escolhido pela regra; os 4 momentos não são permutados.
- **Descritivos:** P4 e EG (os mesmos com `w` = 0,8, a mistura de produção) e P4_L e EG_L (o LightGBM sozinho com viés e calibrador, sem a mistura).

### H99a: retrospectiva (desenvolvimento, sem veredito)

#### Janela, linhas e métricas

Dias de emissão **2025-01-01..2026-10-12**, walk-forward com o refit mensal (nenhum ajuste, nem o da curva, vê o mês que pontua). Linhas pontuadas: `pit_recal.scored_rows` sobre todos os braços entregues (realizado, grade densa de 99 níveis e intervalo entregue finitos em todos), como na H86.

- **Primária:** ganho relativo do **CRPS completo** da saída entregue de EGw contra P4w na Cacimbas, IC 95 % de bloco móvel de 7 dias (`algo_gate.block_skill_ci`, 1000 sorteios, semente 0).
- **Secundárias:** EGw contra EGwp e contra P (CRPS e RMSE do q50, `models.d1.block_bootstrap_skill`); por ano; cobertura do intervalo entregue de 80 %; P(y ≤ q50); desvio máximo do PIT de 10 classes.
- **Descritivas (não decidem):** os `w` escolhidos e a perda pinball de cada `w` da grade na janela de escolha; P4w contra P (o efeito do peso sozinho); EG contra P4 (as colunas com a mistura de produção); EG_L contra P4_L (o LightGBM sozinho); a importância das 9 colunas no último ajuste de EGw; o RMSE da curva dentro da amostra e fora da dobra no último mês; o skill contra a referência forte R da H57, se estiver em cache.

#### Portão G99 (vira candidata a sombra?)

Calculado por `scripts/experiments/plants_ens_mos.py --stage describe`, a criar depois do commit deste registro. Vale se, ao mesmo tempo:

1. **CRPS completo (Cacimbas):** ganho de EGw contra P4w ≥ **1,0 %** (estimativa pontual) **e** limite inferior do IC 95 % > 0;
2. **Placebo (Cacimbas):** ganho de CRPS completo de EGw contra EGwp com limite inferior do IC 95 % > 0;
3. **Contra a produção (Cacimbas):** ganho de CRPS completo de EGw contra P com limite inferior do IC 95 % > 0;
4. **Estabilidade (Cacimbas):** estimativa pontual do ganho de CRPS de EGw contra P4w > 0 em 2025 **e** ≥ 0 em 2026;
5. **RMSE do q50 (Cacimbas):** ganho pontual de EGw contra P4w ≥ 0 **e** contra P ≥ 0;
6. **Calibração (Cacimbas):** cobertura do intervalo entregue de 80 % de EGw em **0,80 ± 0,03** e desvio máximo do PIT de EGw menor ou igual ao de P mais 0,01;
7. **Controle (Malhadinha), nunca piorar:** EGw da Malhadinha (com o seu próprio `w`) contra a P da Malhadinha, em CRPS completo **e** em RMSE do q50: estimativa pontual ≥ 0 **e** limite inferior do IC 95 % ≥ −0,5 %. Se o controle falha, o portão não vale;
8. **Igualdade:** P reproduz os caches de produção nas duas usinas; com `w` = 0,8 e sem colunas, a mistura do estudo é `plants_d1.mix_with_members` bit a bit.

Se G99 vale, a variante é **candidata a sombra** na Cacimbas (rótulo máximo; nada é declarado por este estudo). Se não vale, fica **descritiva**. O resultado é gravado na seção "Resultado" por commit, antes de qualquer declaração.

### Vazamento: testes exigidos antes de qualquer número

Todos vistos primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_plants_ens_mos.py`, no mundo sintético da H86:

1. **Corrida certa e membro a membro.** As colunas `mos_*` vêm só da corrida das 00 UTC de D; a curva é aplicada ao vento de cada membro (uma versão que a aplica ao vento médio falha).
2. **Envenenamento do futuro, tolerância zero.** Corromper o realizado, o NWP e as corridas do ensemble posteriores ao corte de produção do primeiro dia D de um mês deixa as 9 colunas e os quantis de EG (brutos, intervalo e grade densa) de todos os dias de emissão até D **idênticos**; envenenar a partir de D−2 os muda.
3. **Controle vermelho permanente.** Uma versão que lê a corrida das 00 UTC de D+1 é apanhada pelo teste 2.
4. **A escolha do peso só lê a janela de escolha.** Corromper o realizado e as previsões fora de 2024-10-01..2024-12-31 não muda a perda pinball de nenhum `w` nem o `w` escolhido; corromper dentro dela muda a perda.
5. **A mistura.** Com `w` = 0,8, a mistura do estudo é `plants_d1.mix_with_members` bit a bit; `w` é o peso da média dos membros (com `w` = 0, a mistura é o LightGBM corrigido).
6. **Placebo, início do treino e produção intacta.** EGwp permuta só as 5 `mos_*`; nenhum ajuste de P4w, EGw ou EGwp vê linha com dia de emissão anterior a 2024-04-01 nem alvo do mês pontuado; P é `plants_obs_wind.walk_forward` (a receita de produção) bit a bit.

### Família de Holm (política do ledger, item 6)

A incumbente equivalente é a **produção** das usinas. A variante só entraria na família de promoção se G99 valesse **e** EGw vencesse P no recorte 2026-01-01..2026-10-12, na Cacimbas, com IC 95 % > 0 em CRPS completo **e** em RMSE do q50. Relatado, não declarado.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12, inclusive o G99; os braços descritivos, o placebo sozinho, os `w` escolhidos, os recortes por ano e a importância; qualquer variante derivada depois de ver o resultado (outra grade ou outra janela de escolha do peso, outra regra de empate, os membros neurais com as colunas, outra curva, outros pontos de grade, só a curva sem os momentos): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda `src/`, `scripts/plants_d1.py`, a emissão, a receita, a mistura, o calibrador nem a faixa servida das usinas, nem `config/`. Não declara sombra. Não baixa dado nem acessa a rede. Não aparece em produto nenhum. Não reajusta nada depois de ver resultado.

### Fora do escopo

O NE agregado (H90, H96), as usinas solares, os membros neurais com as colunas, o plano de corte do ONS nas usinas e a fonte ao vivo de uma eventual sombra.

### Como rodar (a criar depois do commit deste registro)

```
NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts nice -n 15 python scripts/experiments/plants_ens_mos.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/plants_ens_mos.py --stage describe` em 2026-10-24. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a variante vira candidata a sombra (portão G99), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do pré-registro (`tests/experiments/test_plants_ens_mos.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número.

Insumos: o IFS ENS de `data/raw/ifs_ens_plants/runs/` (H86; snapshot(s) 4XXF438WAASKHFG3GRVG, 925 corridas 00 UTC de 2024-04-01 a 2026-10-12), o quadro de produção das usinas (`plants_obs_wind.production_frame`), os membros do cache de produção (`plants_obs_wind.cached_members`) e o calibrador `mondrian_median_aci`. Versões: pandas 3.0.6, numpy 2.5.4, lightgbm 4.7.0.

### Verificações e pesos escolhidos

- Cacimbas: 15438 horas pontuadas em 647 dias, as mesmas em todos os braços; P contra os caches de produção → reproduz ({"lgbm": {"rows": 17646, "missing": 0, "max_abs": 0.0}, "seed": {"rows": 17646, "missing": 0, "max_abs": 0.0}}). Pesos dos membros escolhidos em 2024-10..12 (P4w w = 0.9 (2208 horas; pinball em w = 0,8: 3.9717, no escolhido: 3.9699); EGw w = 0.9 (2208 horas; pinball em w = 0,8: 3.9747, no escolhido: 3.9702); EGwp w = 0.9 (2208 horas; pinball em w = 0,8: 3.9694, no escolhido: 3.9682)).
- Malhadinha: 15438 horas pontuadas em 647 dias, as mesmas em todos os braços; P contra os caches de produção → reproduz ({"lgbm": {"rows": 17646, "missing": 0, "max_abs": 0.0}, "seed": {"rows": 17646, "missing": 0, "max_abs": 0.0}}). Pesos dos membros escolhidos em 2024-10..12 (P4w w = 0.8 (2208 horas; pinball em w = 0,8: 1.0906, no escolhido: 1.0906); EGw w = 0.7 (2208 horas; pinball em w = 0,8: 1.0879, no escolhido: 1.0871); EGwp w = 0.7 (2208 horas; pinball em w = 0,8: 1.0884, no escolhido: 1.0880)).

**Cacimbas** (saída entregue; CRPS completo e RMSE da mediana da grade em MW)

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|
| P | 9.693 | 17.603 | 0.523 | 0.799 | 43.3 | 0.0292 |
| P4w | 9.696 | 17.611 | 0.525 | 0.799 | 43.2 | 0.0303 |
| EGw | 9.686 | 17.590 | 0.524 | 0.799 | 43.2 | 0.0307 |
| EGwp | 9.688 | 17.595 | 0.524 | 0.799 | 43.2 | 0.0313 |
| P4 | 9.700 | 17.613 | 0.522 | 0.800 | 43.3 | 0.0304 |
| EG | 9.677 | 17.569 | 0.523 | 0.800 | 43.1 | 0.0299 |
| P4_L | 9.961 | 18.083 | 0.513 | 0.800 | 44.1 | 0.0240 |
| EG_L | 9.840 | 17.878 | 0.511 | 0.800 | 43.8 | 0.0259 |

| comparação | CRPS | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2026 |
|---|---|---|---|---|---|
| EGw vs P4w | +0.10 % [+0.02; +0.20] | +0.09 % [-0.02; +0.20] | +0.12 % [-0.05; +0.26] | +0.12 % [+0.04; +0.21] | +0.13 % [-0.02; +0.27] |
| EGw vs EGwp | +0.02 % [-0.06; +0.10] | +0.01 % [-0.05; +0.06] | +0.03 % [-0.13; +0.19] | +0.02 % [-0.03; +0.08] | +0.04 % [-0.06; +0.17] |
| EGw vs P | +0.07 % [-0.09; +0.24] | +0.06 % [-0.15; +0.27] | +0.09 % [-0.19; +0.34] | +0.07 % [-0.07; +0.24] | +0.12 % [-0.15; +0.35] |
| P4w vs P | -0.03 % [-0.16; +0.10] | -0.04 % [-0.20; +0.12] | -0.02 % [-0.21; +0.13] | -0.05 % [-0.16; +0.08] | -0.01 % [-0.18; +0.12] |
| EG vs P4 | +0.23 % [+0.07; +0.41] | +0.21 % [-0.02; +0.42] | +0.27 % [-0.00; +0.53] | +0.25 % [+0.10; +0.41] | +0.31 % [+0.05; +0.55] |
| EGwp vs P4w | +0.09 % [-0.02; +0.19] | +0.09 % [-0.01; +0.18] | +0.09 % [-0.15; +0.27] | +0.09 % [+0.00; +0.18] | +0.09 % [-0.13; +0.25] |
| EG_L vs P4_L | +1.21 % [+0.55; +1.93] | +1.03 % [+0.05; +2.03] | +1.47 % [+0.47; +2.49] | +1.13 % [+0.44; +1.89] | +1.61 % [+0.52; +2.65] |

Importância no último ajuste de EGw (39 colunas): `ens_mean` 5.6 % (posição 5), `ens_p10` 0.8 % (posição 16), `ens_p90` 4.1 % (posição 6), `ens_sd` 0.2 % (posição 35), `mos_mean` 8.8 % (posição 3), `mos_p10` 19.3 % (posição 2), `mos_p50` 29.7 % (posição 1), `mos_p90` 1.0 % (posição 13), `mos_sd` 0.4 % (posição 27). Curva do último mês (2026-10-01): RMSE de `mos_mean` contra y/capacidade dentro da amostra 0.2161, fora da dobra 0.2177.

**Malhadinha** (saída entregue; CRPS completo e RMSE da mediana da grade em MW)

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|
| P | 2.663 | 4.858 | 0.534 | 0.807 | 11.6 | 0.0603 |
| P4w | 2.663 | 4.858 | 0.533 | 0.806 | 11.5 | 0.0604 |
| EGw | 2.655 | 4.845 | 0.532 | 0.806 | 11.5 | 0.0577 |
| EGwp | 2.653 | 4.840 | 0.532 | 0.806 | 11.5 | 0.0584 |
| P4 | 2.663 | 4.858 | 0.533 | 0.806 | 11.5 | 0.0604 |
| EG | 2.657 | 4.848 | 0.534 | 0.806 | 11.5 | 0.0575 |
| P4_L | 2.745 | 5.021 | 0.521 | 0.804 | 11.9 | 0.0518 |
| EG_L | 2.721 | 4.985 | 0.518 | 0.804 | 11.8 | 0.0484 |

| comparação | CRPS | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2026 |
|---|---|---|---|---|---|
| EGw vs P4w | +0.30 % [-0.00; +0.61] | +0.37 % [-0.06; +0.85] | +0.18 % [-0.19; +0.54] | +0.27 % [-0.03; +0.58] | +0.31 % [-0.04; +0.66] |
| EGw vs EGwp | -0.07 % [-0.33; +0.19] | -0.12 % [-0.50; +0.23] | -0.00 % [-0.35; +0.30] | -0.10 % [-0.35; +0.14] | +0.08 % [-0.23; +0.38] |
| EGw vs P | +0.30 % [-0.01; +0.62] | +0.43 % [-0.04; +0.90] | +0.10 % [-0.29; +0.47] | +0.28 % [-0.04; +0.60] | +0.21 % [-0.13; +0.56] |
| P4w vs P | +0.00 % [-0.10; +0.11] | +0.06 % [-0.10; +0.21] | -0.08 % [-0.18; +0.01] | +0.01 % [-0.10; +0.11] | -0.11 % [-0.19; -0.03] |
| EG vs P4 | +0.24 % [+0.04; +0.45] | +0.16 % [-0.12; +0.45] | +0.36 % [+0.08; +0.64] | +0.20 % [+0.01; +0.39] | +0.40 % [+0.12; +0.67] |
| EGwp vs P4w | +0.37 % [+0.13; +0.62] | +0.49 % [+0.14; +0.82] | +0.18 % [-0.16; +0.60] | +0.37 % [+0.13; +0.62] | +0.23 % [-0.10; +0.62] |
| EG_L vs P4_L | +0.88 % [-0.02; +1.80] | +0.27 % [-1.13; +1.56] | +1.77 % [+0.53; +3.02] | +0.73 % [-0.20; +1.68] | +2.19 % [+1.03; +3.32] |

Importância no último ajuste de EGw (39 colunas): `ens_mean` 1.7 % (posição 15), `ens_p10` 1.2 % (posição 19), `ens_p90` 5.0 % (posição 4), `ens_sd` 0.4 % (posição 33), `mos_mean` 2.1 % (posição 12), `mos_p10` 3.7 % (posição 8), `mos_p50` 27.1 % (posição 1), `mos_p90` 4.5 % (posição 7), `mos_sd` 1.0 % (posição 23). Curva do último mês (2026-10-01): RMSE de `mos_mean` contra y/capacidade dentro da amostra 0.2319, fora da dobra 0.2386.

### Portão G99

| item | vale? |
|---|---|
| 1 CRPS de EGw contra P4w ≥ 1,0 % e IC > 0 (Cacimbas) | **não vale** |
| 2 EGw contra EGwp com IC > 0 | **não vale** |
| 3 EGw contra P com IC > 0 | **não vale** |
| 4 contra P4w > 0 em 2025 e ≥ 0 em 2026 | vale |
| 5 RMSE do q50 contra P4w e contra P ≥ 0 | vale |
| 6 cobertura 0,80 ± 0,03 e PIT ≤ P + 0,01 | vale |
| 7 controle Malhadinha (EGw contra P: pontual ≥ 0 e limite inferior ≥ −0,5 %, CRPS e RMSE) | vale |
| 8 igualdade (P = caches de produção) | vale |

**Resultado de G99:** **não vale**: a variante fica **descritiva**, nada é emitido nem declarado.

<!-- G99 {"family": false, "holds": false, "items": {"1_crps": false, "2_placebo": false, "3_vs_prod": false, "4_years": true, "5_rmse": true, "6_calib": true, "7_control": true, "8_equality": true}} -->

### Família de Holm (relato)

Recorte 2026, Cacimbas, EGw contra P: CRPS +0.09 % [-0.19; +0.34], RMSE +0.12 % [-0.15; +0.35] → não entra na família.

## Desvio do pré-registro

Escrito em 2026-10-24, **antes** de qualquer número do portão (o código e os testes só rodaram no mundo sintético da H86), no mesmo commit do código. A seção "## Pré-registro" não muda (sha256 `ee728403e4c8…c5288cb`). São leituras que o texto deixou ao código; nenhuma muda o método, as métricas, os braços ou o portão.

1. **A curva com um sítio.** `ne_ens_members.month_columns` roda com `SITES` = {ponto da usina} e `CURVE_PARAMS` copiado com `monotone_constraints = [1, 0]` (globais trocadas só dentro de um gerenciador de contexto e restauradas, teste). O quadro que a curva lê tem `y` recortado em [0, capacidade] e `scale` = capacidade, então o rótulo é y / capacidade em [0, 1].
2. **Pinball da escolha do peso.** `evaluation.probabilistic.pinball_by_level` nos níveis 0,1, 0,5 e 0,9, média dos três; para cada `w`, entram as horas da janela com realizado e os três quantis da mistura finitos.
3. **O peso de cada braço.** P4w, EGw e EGwp têm cada um o seu `w`, escolhido sobre o próprio LightGBM; P, P4 e EG usam 0,8; os `_L` não têm membros (a mistura sem membros devolve o LightGBM corrigido, teste).
4. **O teste de envenenamento** confere EG com `w` = 0,8, como o texto pede ("os quantis de EG"): no mundo sintético a janela de escolha cobre dezembro de 2024, depois do dia D do teste; no dado real a janela termina antes do primeiro dia pontuado. A janela de escolha tem o seu próprio teste (item 4).
5. **Igualdade.** P entregue com `w` = 0,8 contra os caches (`plants_obs_wind.reproduces_caches`, o item da H86), antes de qualquer braço com as colunas; a mistura do estudo com `w` = 0,8 é `plants_d1.mix_with_members` bit a bit (teste).
6. **IC.** `pit_recal.compare`: o portão lê o IC de 95 % do CRPS (`crps95`, também por ano) e o do RMSE do q50.

## Leitura do resultado (2026-10-24, depois do número)

Descritiva; não muda o método nem o portão.

1. **Nulo na saída entregue.** Na Cacimbas, EGw ganha de P4w +0,10 % [+0,02; +0,20] de CRPS completo (um décimo do limiar de 1,0 %), não se distingue do placebo EGwp (+0,02 % [−0,06; +0,10]) e não vence a produção (+0,07 % [−0,09; +0,24]). **G99 não vale**; a variante fica descritiva. A Malhadinha não piora (EGw contra P +0,30 % [−0,01; +0,62], RMSE +0,28 %).
2. **O peso não resolveu a diluição.** A regra escolheu `w` = 0,9 para os membros nos três braços da Cacimbas (e 0,8 / 0,7 na Malhadinha): em 2024-10..12 o LightGBM, treinado com só ~6 meses de ensemble, era mais fraco que os membros, e a regra deu ainda **mais** peso a eles. Escolher o peso nessa janela curta, com modelos jovens, é a fraqueza da opção (a): ela não mede o LightGBM maduro de 2025-26. Isso não estava escrito no pré-registro como risco e fica declarado aqui. Com `w` = 0,9 o LightGBM pesa 0,1 na mistura, e o ganho entregue fica em cerca de um décimo do ganho do LightGBM sozinho (+1,21 % × 0,1 ≈ +0,12 %; observado +0,10 %): **o item 1 (≥ 1,0 %) ficou inalcançável assim que a regra escolheu 0,9**, e o nulo da saída entregue diz respeito à opção (a), não às colunas. As diferenças de pinball que decidiram o peso são pequenas (0,9 contra 0,8 na Cacimbas: 0,0018 MW em 2 208 horas) e a regra não tinha teste de estabilidade (revisão independente).
3. **A curva no ponto da usina quase não acrescenta aos momentos.** O LightGBM sozinho com as 9 colunas (EG_L contra P4_L) ganha +1,21 % [+0,55; +1,93] na Cacimbas, contra +1,14 % dos 4 momentos sozinhos na H86 (E_L contra P4_L): a diferença é de 0,07 ponto. Com um só ponto de grade não há coerência espacial entre sítios para a curva aproveitar (o mecanismo (i) da H90), e a não linearidade sozinha rende pouco; a curva tem RMSE de 0,22 da capacidade fora da dobra.
4. **O que fica:** na Malhadinha o placebo EGwp ganha de P4w +0,37 % [+0,13; +0,62], acima de EGw: como o EGwp mantém os 4 momentos reais (só as 5 `mos_*` são permutadas), esse ganho é o dos momentos, como na H86, e não informação da curva (revisão independente). Uma hipótese nova (que nasceria deste resultado) teria de levar o ensemble para os membros neurais, a opção (b), ou escolher o peso numa janela com modelos maduros, o que exigiria um período fora do desenvolvimento que não existe antes de 2025.
5. **Não verificado:** a segunda execução para determinismo não foi feita (o resultado é nulo e não sustenta nenhuma candidata).
6. **Revisão independente (fable-advisor, 2026-10-24).** Sem bug que enfraquecesse as colunas (as `mos_*` chegaram ao LightGBM e foram as mais usadas: `mos_p50` em 1º lugar nas duas usinas) e sem vazamento; a regra do peso foi aplicada como registrada. Pedidos aplicados: os itens 2 e 4 desta leitura e a linha do ledger corrigidos, e o teste do desempate passou a exercer também "depois o menor". Esse teste apanhou um defeito do desempate (em ponto flutuante |0,9 − 0,8| < |0,7 − 0,8|, então um empate 0,7 / 0,9 iria para 0,9, contra a regra); corrigido com a distância arredondada. Não afeta o resultado: no `gate.json` nenhum braço teve empate (o mínimo de pinball é único nos seis).
