# Eólicas das usinas com os índices regionais de vento a 100 m da H50 e o peso da mistura escolhido mês a mês no passado (H106)

## Pré-registro

Escrito em 2026-10-24 **antes** de qualquer código de estudo e de qualquer número desta hipótese. Antes do congelamento só se fez leitura de código e de documentos: `docs/results/plants_ens_mos.md` (H99, com o resultado), `docs/results/ne_nwp_points.md` (H50), `scripts/experiments/plants_ens_mos.py` (`mix`, `choose_w`, `score`), `scripts/experiments/plants_ifs_ens.py` (`walk_forward`, `offline`), `scripts/experiments/plants_obs_wind.py` (`production_frame`, `walk_forward`, `cached_members`, `reproduces_caches`), `scripts/experiments/ne_nwp_points.py` (`POINTS`, `regional_index`, `index_specs`, `index_features`, `read_index`), `scripts/plants_d1.py` (`plant_frame`, `recipe`, `apply_bias`, `mix_with_members`), `scripts/experiments/sol_twostage.py` (`placebo_days`) e `scripts/experiments/standard_metrics.py`. **Nenhum** arquivo do cache dos índices (`data/operational/nwp_cache/<modelo>/idx_<r>/`) foi aberto nesta sessão, nenhum quadro das usinas com os índices foi montado, nenhum modelo foi ajustado e nenhum número de nenhum braço abaixo existe. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo, com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** com a linha do ledger (item 7), antes do código. Regra do sha256 do texto: da linha `## Pré-registro` até a linha anterior à primeira linha que começa por `## Resultado` ou por `## Desvio do pré-registro` (ou o fim do arquivo), sem as quebras de linha finais (`algo_gate.prereg_sha`).

O estudo tem uma só parte, **H106a**, retrospectiva e de desenvolvimento, que decide só se a variante vira **candidata a sombra** na Cacimbas. Este estudo não declara nada.

### Origem da hipótese, e o que ela já viu

- **H50** (`ne_nwp_points.md`), eólica agregada do NE: os 9 índices regionais de vento a 100 m (18 pontos do SIGA ponderados pela capacidade, GFS, IFS e ICON × 3 regiões) deram +11,35 % de CRPS completo; **H93** (`ne_bottom_up.md`) +12,44 % com os mesmos pontos por estado. É a maior alavanca medida no projeto.
- Nas usinas os índices **nunca foram testados** (busca no ledger: nenhuma linha com `idx_`, `ne_points` ou H50 nas séries `caci`/`malh`).
- **H86** (`plants_ifs_ens.md`) e **H99** (`plants_ens_mos.md`), nas mesmas usinas: colunas novas que entram só no LightGBM são **diluídas** pela mistura de produção (peso 0,2 do LightGBM, 0,8 da média dos membros AnEn, N-HiTS e TFT): o LightGBM sozinho ganhou +1,1 % a +1,2 % e a saída entregue +0,25 %. Na H99, escolher o peso numa janela fixa de 2024-10..12 deu `w` = 0,9 para os membros (o LightGBM tinha ~6 meses de treino) e anulou o ganho.

Esta hipótese nasce desses resultados vistos; o portão G106 é **necessário, nunca suficiente**. A estimativa a priori honesta não é o +11 % do NE: as duas usinas ficam no norte do Ceará (−3,9; −41,0), fora das três regiões dos índices (`n` RN/PB, `c` sertão PI/PE, `s` BA), e o mecanismo que resta é a coerência sinótica do vento entre regiões, não a representatividade do ponto.

### Como a diluição é tratada (decidido aqui, antes de qualquer número)

As três saídas eram (a) o peso da mistura escolhido numa janela anterior ao teste com mais histórico que 2024-Q4, (b) as colunas também nos membros neurais e (c) o LightGBM sozinho como braço descritivo. **Escolhidas: (a), na forma mês a mês, mais (c).** Justificativa:

- **Por que não uma janela fixa antes de 2025.** As previsões fora da amostra começam no aquecimento do conformal, 2024-10-01 (`WARMUP_START`); antes de 2025 não existe janela maior que 2024-Q4, e foi ela que falhou na H99 (modelos jovens, `w` = 0,9).
- **(a) mês a mês, janela expansiva, só passado.** Para cada mês M que a walk-forward produz, o peso dos membros `w_M` é escolhido na grade fixa {0,0; 0,1; …; 1,0} pela perda pinball média dos três quantis (q0.1, q0.5, q0.9) da mistura **já com o viés de 14 dias** (antes do calibrador), nas linhas com realizado e com os três quantis da mistura finitos cujo **dia de emissão é ≥ 2024-10-01** e cujo **alvo é ≤ `obs_cutoff(M)`** (D−1 23:00 do primeiro dia do mês, o mesmo corte do refit mensal). A janela cresce com o histórico: em 2025-01 tem 2024-10..12, em 2026-06 tem 20 meses, quase todos de modelos maduros. Se a janela tiver menos de **28 dias de emissão** distintos, `w_M` = 0,8 (o de produção; isso só acontece em 2024-10). Empate: o valor mais perto de 0,8 (distância arredondada a 6 casas), depois o menor. A escolha é feita **por usina, por braço e por mês**, e a mesma regra vale para a referência só com o peso (Pw), para a variante (Q) e para o placebo (Qp); o ganho do reajuste do peso não é creditado aos índices, porque o placebo tem o mesmo número de colunas e a mesma regra. Parâmetros escolhidos com dados: **1 por braço, usina e mês** (o `w_M`), sempre com dados anteriores ao mês.
- **(b) fica de fora por custo e por contrato.** As covariáveis dos membros neurais são uma lista fixa (`d1_ensemble.NN_COV`); pôr colunas nelas muda a arquitetura deles, e retreinar mês a mês os membros neurais, com 3 sementes cada, nas duas usinas, levaria horas de CPU numa máquina que roda a emissão de produção e outras duas frentes. É outro modelo e outro registro.
- **(c) entra como descritivo:** o LightGBM sozinho com viés e calibrador, sem a mistura (P_L e Q_L), mede o teto que a mistura dilui.

### Hipótese

Na Cacimbas, acrescentar ao LightGBM da receita de produção das usinas os 9 índices regionais de vento a 100 m da H50, e misturar com os membros com o peso escolhido mês a mês só com o passado, reduz o CRPS completo da previsão entregue da D+1 contra a produção, sem que o ganho venha de colunas quaisquer (placebo) e sem piorar a Malhadinha.

### Séries

`cacimbas` (usina prioritária; **única célula decisiva**, m = 1, IC de 95 %) e `malhadinha` (**controle**: nunca pode piorar). Emissão em D 13:00 BRT, alvo D+1 00 a 23 h, tudo em UTC−3.

### Dados e colunas

- **Os 9 índices:** os da H50, sem mudança: `ne_nwp_points.POINTS` (18 pontos e pesos fixos), `regional_index`, `index_specs` e `index_features` (colunas `nwp_[<tag>_]wind_speed_100m_idx_<r>`, r ∈ {n, c, s}, GFS, IFS 0,25° e ICON), lidos do cache versionado `data/operational/nwp_cache/<modelo>/idx_<r>/` por `ne_nwp_points.read_index`. Nada é baixado; a rede é recusada.
- **Ponto no tempo:** os 9 índices entram no quadro da usina pelo próprio construtor de produção, `plants_d1.plant_frame(..., nwp_specs=index_specs(...))` (a versão da rodada disponível na emissão sai do `select_version` de produção por NWP, com `assert_point_in_time`), e são juntados ao quadro de produção das usinas (`plants_obs_wind.production_frame`) por (dia de emissão, hora). As linhas são **as do quadro de produção**, iguais em todos os braços; um índice ausente fica NaN (o LightGBM o trata nativamente, como as colunas do ensemble na H86), nada é preenchido nem renormalizado. Se em alguma das 9 colunas mais de **3 %** das linhas pontuadas forem NaN, o estudo para e grava o defeito (a regra `MAX_DROPPED_SHARE` de produção).
- **Receita, fora as colunas e o peso:** a de produção das usinas (`plants_d1.recipe`: `WIND_PARAMS`, parada antecipada, viés de 14 dias, mistura com os membros do cache de produção `plants_obs_wind.cached_members`, que recusa treinar, calibrador `mondrian_median_aci`, recorte em [0, capacidade]). Os índices entram **só no LightGBM**; os membros ficam inalterados.
- **Início do treino:** 2024-03-01 (`NWP_TRAIN_START`) em todos os braços, o mesmo da produção (o cache dos índices começa em 2024-03, `ne_nwp_points.FIRST`). Não há braço P4: o início do treino não muda.

### Braços (por usina)

- **P** = produção exata (`w` = 0,8, sem índices). Tem de reproduzir os caches de produção (`plants_obs_wind.reproduces_caches`), senão o estudo para.
- **Pw** = o LightGBM de P com o `w_M` escolhido pela regra (descritivo: o efeito do peso sozinho).
- **Q** = P + os 9 índices no LightGBM, com o seu `w_M` escolhido pela regra (o braço **primário**).
- **Qp** (placebo) = Q com os 9 índices de **outro dia de emissão do mesmo mês-calendário** (`sol_twostage.placebo_days`, semente 0, as 24 horas e as 9 colunas de um dia juntas, a regra da H90 e da H99), com o seu `w_M` escolhido pela regra.
- **Descritivos:** Q8 (Q com `w` = 0,8, a mistura de produção), P_L e Q_L (o LightGBM sozinho com viés e calibrador, sem a mistura).

### H106a: retrospectiva (desenvolvimento, sem veredito)

#### Janela, linhas e métricas

Dias de emissão **2025-01-01..2026-10-12**, walk-forward com o refit mensal (nenhum ajuste nem nenhuma escolha de peso vê alvo posterior ao corte do mês que pontua). Linhas pontuadas: `pit_recal.scored_rows` sobre todos os braços entregues (realizado, grade densa de 99 níveis e intervalo entregue finitos em todos), como na H86 e na H99.

- **Primária:** ganho relativo do **CRPS completo** da saída entregue de Q contra P na Cacimbas, IC 95 % de bloco móvel de 7 dias (`algo_gate.block_skill_ci`, 1000 sorteios, semente 0).
- **Secundárias:** Q contra Qp; o RMSE da mediana da grade densa (`models.d1.block_bootstrap_skill`); por ano; cobertura do intervalo entregue de 80 %; P(y ≤ q50); desvio máximo do PIT de 10 classes.
- **Descritivas (não decidem):** os `w_M` escolhidos por mês e braço; Pw contra P (o peso sozinho); Q contra Pw; Q8 contra P (os índices com a mistura de produção); Qp contra P; Q_L contra P_L (o LightGBM sozinho); a importância das 9 colunas no último ajuste de Q; a fração de NaN de cada índice nas linhas pontuadas.
- **Métricas padrão (descritivas):** NMAE e NRMSE em % da capacidade (`capacity_mw` de `config/plants.toml`) com IC de bloco de 7 dias, de P, Q, Qp e do ONS `prev` (`val_previsao`) e `prog` (`val_programado`) do cache de `ons_compare`, nas mesmas linhas pontuadas onde o ONS existe, em **todas as horas**, nas horas **com corte** e **sem corte** (corte do ONS > 1 % da capacidade, `standard_metrics.cut_state`), com as diferenças Q − P, Q − prev, Q − prog e P − prog (`standard_metrics.score`, `level_ci`). O q50 de cada braço é a mediana da grade densa entregue, a mesma do RMSE do portão.

#### Portão G106 (vira candidata a sombra?)

Calculado por `scripts/experiments/plants_points.py --stage describe`, a criar depois do commit deste registro. Vale se, ao mesmo tempo:

1. **CRPS completo (Cacimbas):** ganho de Q contra P com limite inferior do IC 95 % > 0;
2. **Placebo (Cacimbas):** ganho de CRPS completo de Q contra Qp com limite inferior do IC 95 % > 0;
3. **Item 6 da política (Cacimbas):** estimativa pontual do ganho de CRPS completo de Q contra P no recorte **2026** (2026-01-01..2026-10-12) ≥ 0;
4. **RMSE (Cacimbas):** ganho pontual do RMSE da mediana de Q contra P ≥ 0;
5. **Calibração (Cacimbas):** cobertura do intervalo entregue de 80 % de Q em **0,80 ± 0,03**;
6. **Controle (Malhadinha), nunca piorar:** Q da Malhadinha (com o seu próprio `w_M`) contra a P da Malhadinha, em CRPS completo **e** em RMSE da mediana: estimativa pontual ≥ 0 **e** limite inferior do IC 95 % ≥ −0,5 %. Se o controle falha, o portão não vale;
7. **Igualdade:** P reproduz os caches de produção nas duas usinas; com `w` = 0,8 em todos os meses, a mistura do estudo é `plants_d1.mix_with_members` bit a bit; nenhum índice tem mais de 3 % de NaN nas linhas pontuadas.

Se G106 vale, a variante Q é **candidata a sombra** na Cacimbas (rótulo máximo; nada é declarado por este estudo; a fonte ao vivo dos 18 pontos já existe para a sombra `ne_points`). Se não vale, fica **descritiva**. O resultado é gravado na seção "Resultado" por commit, antes de qualquer declaração.

### Vazamento: testes exigidos antes de qualquer número

Todos vistos primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_plants_points.py`, em mundos sintéticos:

1. **Os índices no quadro da usina são de ponto no tempo.** No mundo sintético de `tests/scripts/test_plants_d1.py`, `plants_d1.plant_frame` com as especificações dos índices: a proveniência das 9 colunas é ≤ a hora de emissão de D; envenenar o cache dos índices nas horas posteriores a D+1 23:00 deixa as 9 colunas de D **idênticas**; mudar o cache nas horas-alvo de D as muda.
2. **Envenenamento do futuro, tolerância zero.** No mundo sintético da H86 com 9 colunas de índice: corromper o realizado posterior ao corte de produção do primeiro dia D de um mês, e os índices e o NWP dos dias de emissão posteriores a D, deixa os `w_M` e os quantis de Q (brutos, mistura, intervalo e grade densa) de todos os dias de emissão até D **idênticos**; envenenar a partir de D−2 os muda.
3. **Controle vermelho permanente.** Uma escolha de peso que lê os alvos do próprio mês M (janela até o fim de M) é apanhada pelo teste 2.
4. **A escolha do peso só lê a sua janela.** Corromper o realizado e as previsões fora de [2024-10-01, `obs_cutoff(M)`] não muda a perda de nenhum `w` nem o `w_M`; corromper dentro dela muda a perda; com menos de 28 dias na janela, `w_M` = 0,8; o desempate segue a regra (mais perto de 0,8, depois o menor).
5. **A mistura.** Com `w` = 0,8 em todos os meses, a mistura do estudo é `plants_d1.mix_with_members` bit a bit; cada mês usa o seu `w_M`.
6. **Placebo e produção intacta.** Qp troca só as 9 colunas de índice, por dias inteiros do mesmo mês; P é `plants_obs_wind.walk_forward` (a receita de produção) bit a bit; nenhum ajuste vê alvo do mês pontuado.

### Família de Holm (política do ledger, item 6)

A incumbente equivalente é a **produção** das usinas. A variante só entraria na família de promoção se G106 valesse **e** Q vencesse P no recorte 2026-01-01..2026-10-12, na Cacimbas, com IC 95 % > 0 em CRPS completo **e** em RMSE da mediana. Relatado, não declarado.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12, inclusive o G106; os braços descritivos, o placebo sozinho, os `w_M` escolhidos, os recortes por ano, as métricas padrão e a importância; qualquer variante derivada depois de ver o resultado (outra grade, outra janela ou outra regra do peso, um peso fixo, os membros neurais com os índices, outros pontos, índices recalculados para o norte do Ceará, só alguns dos 9 índices): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda `src/`, `scripts/plants_d1.py`, a emissão, a receita, a mistura, o calibrador nem a faixa servida das usinas, nem `config/`. Não declara sombra. Não baixa dado nem acessa a rede. Não aparece em produto nenhum. Não reajusta nada depois de ver resultado.

### Fora do escopo

O NE agregado (H50, H93, H97, H100, H101, H103), as usinas solares, os membros neurais com os índices (opção (b)), o IFS ENS das usinas (H86, H99), o plano de corte do ONS nas usinas e a fonte ao vivo de uma eventual sombra.

### Como rodar (a criar depois do commit deste registro)

```
NEML_NWP_OFFLINE=1 OMP_NUM_THREADS=3 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 python scripts/experiments/plants_points.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/plants_points.py --stage describe` em 2026-10-24. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a variante vira candidata a sombra (portão G106), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do pré-registro (`tests/experiments/test_plants_points.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número.

Insumos: os 9 índices do cache versionado `data/operational/nwp_cache/<modelo>/idx_<r>/` (H50), o quadro de produção das usinas (`plants_obs_wind.production_frame`), os membros do cache de produção (`plants_obs_wind.cached_members`), o calibrador `mondrian_median_aci` e o cache do ONS de `ons_compare` (métricas padrão). Versões: pandas 3.0.6, numpy 2.5.4, lightgbm 4.7.0.

### Verificações e pesos escolhidos

- Cacimbas: 15438 horas pontuadas em 647 dias, as mesmas em todos os braços; P contra os caches de produção → reproduz ({"lgbm": {"rows": 17646, "missing": 0, "max_abs": 0.0}, "seed": {"rows": 17646, "missing": 0, "max_abs": 0.0}}); mistura com w = 0,8 em todos os meses contra `mix_with_members` → bit a bit; maior fração de NaN de um índice nas linhas pontuadas 0.00 %. Pesos dos membros por mês pontuado (Pw: 0.5×1, 0.6×2, 0.7×4, 0.8×11, 0.9×4 (mês de 2026-10: 0.8); Q: 0.5×3, 0.6×2, 0.7×7, 0.8×10 (mês de 2026-10: 0.8); Qp: 0.6×1, 0.7×4, 0.8×3, 0.9×14 (mês de 2026-10: 0.9)).
- Malhadinha: 15438 horas pontuadas em 647 dias, as mesmas em todos os braços; P contra os caches de produção → reproduz ({"lgbm": {"rows": 17646, "missing": 0, "max_abs": 0.0}, "seed": {"rows": 17646, "missing": 0, "max_abs": 0.0}}); mistura com w = 0,8 em todos os meses contra `mix_with_members` → bit a bit; maior fração de NaN de um índice nas linhas pontuadas 0.00 %. Pesos dos membros por mês pontuado (Pw: 0.7×9, 0.8×12, 0.9×1 (mês de 2026-10: 0.8); Q: 0.7×14, 0.8×7, 0.9×1 (mês de 2026-10: 0.7); Qp: 0.7×5, 0.8×15, 0.9×1, 1.0×1 (mês de 2026-10: 0.8)).

**Cacimbas** (saída entregue; CRPS completo e RMSE da mediana da grade em MW)

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|
| P | 9.693 | 17.603 | 0.523 | 0.799 | 43.3 | 0.0292 |
| Pw | 9.702 | 17.616 | 0.525 | 0.800 | 43.3 | 0.0287 |
| Q | 9.698 | 17.604 | 0.524 | 0.800 | 43.3 | 0.0292 |
| Qp | 9.700 | 17.613 | 0.525 | 0.800 | 43.3 | 0.0298 |
| Q8 | 9.689 | 17.591 | 0.524 | 0.799 | 43.3 | 0.0293 |
| P_L | 9.928 | 18.007 | 0.512 | 0.800 | 43.8 | 0.0253 |
| Q_L | 9.897 | 17.941 | 0.513 | 0.800 | 43.8 | 0.0275 |

| comparação | CRPS | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2026 |
|---|---|---|---|---|---|
| Q vs P | -0.05 % [-0.19; +0.09] | -0.04 % [-0.22; +0.14] | -0.07 % [-0.33; +0.18] | -0.01 % [-0.15; +0.13] | -0.08 % [-0.28; +0.11] |
| Q vs Qp | +0.02 % [-0.18; +0.20] | +0.08 % [-0.12; +0.28] | -0.07 % [-0.43; +0.28] | +0.05 % [-0.13; +0.22] | -0.08 % [-0.37; +0.24] |
| Q vs Pw | +0.04 % [-0.10; +0.19] | +0.02 % [-0.11; +0.14] | +0.07 % [-0.23; +0.35] | +0.07 % [-0.05; +0.19] | +0.03 % [-0.21; +0.26] |
| Pw vs P | -0.09 % [-0.18; -0.01] | -0.06 % [-0.19; +0.06] | -0.14 % [-0.24; -0.04] | -0.07 % [-0.16; +0.01] | -0.10 % [-0.22; -0.01] |
| Q8 vs P | +0.04 % [-0.04; +0.14] | +0.05 % [-0.04; +0.15] | +0.04 % [-0.14; +0.24] | +0.07 % [-0.00; +0.15] | +0.02 % [-0.12; +0.17] |
| Qp vs P | -0.07 % [-0.18; +0.03] | -0.12 % [-0.27; +0.03] | +0.00 % [-0.17; +0.16] | -0.06 % [-0.16; +0.04] | +0.00 % [-0.17; +0.15] |
| Q_L vs P_L | +0.31 % [-0.06; +0.80] | +0.52 % [+0.07; +1.16] | +0.00 % [-0.67; +0.80] | +0.37 % [+0.02; +0.81] | -0.01 % [-0.57; +0.55] |

Importância no último ajuste de Q (39 colunas): `wind_speed_100m_idx_n` 0.5 % (posição 25), `wind_speed_100m_idx_c` 0.4 % (posição 26), `wind_speed_100m_idx_s` 1.2 % (posição 15), `ifs_wind_speed_100m_idx_n` 0.5 % (posição 24), `ifs_wind_speed_100m_idx_c` 0.4 % (posição 29), `ifs_wind_speed_100m_idx_s` 0.8 % (posição 20), `icon_wind_speed_100m_idx_n` 0.2 % (posição 35), `icon_wind_speed_100m_idx_c` 0.4 % (posição 28), `icon_wind_speed_100m_idx_s` 0.4 % (posição 27).

Métricas padrão, Cacimbas (q50 = mediana da grade entregue; capacidade 86.1 MW; IC de bloco de 7 dias):

*todas as horas*

15390 horas em 645 dias.

| método | NMAE % cap. | NRMSE % cap. |
|---|---|---|
| P | 15.98 [15.45; 16.56] | 20.44 [19.82; 21.16] |
| Q | 15.99 [15.46; 16.57] | 20.44 [19.83; 21.17] |
| Qp | 15.99 [15.46; 16.57] | 20.45 [19.82; 21.18] |
| prev | 17.33 [16.62; 18.15] | 22.88 [21.90; 23.94] |
| prog | 16.44 [15.81; 17.16] | 21.76 [20.98; 22.66] |
| Q − P (pp) | +0.01 [-0.01; +0.04] | +0.00 [-0.03; +0.03] |
| Q − prev (pp) | -1.34 [-1.80; -0.88] | -2.44 [-3.09; -1.82] |
| Q − prog (pp) | -0.44 [-0.81; -0.05] | -1.32 [-1.83; -0.80] |
| P − prog (pp) | -0.46 [-0.83; -0.06] | -1.33 [-1.83; -0.81] |

*com corte*

5275 horas em 552 dias.

| método | NMAE % cap. | NRMSE % cap. |
|---|---|---|
| P | 15.92 [14.91; 17.06] | 20.98 [19.69; 22.33] |
| Q | 15.90 [14.88; 17.02] | 20.92 [19.64; 22.24] |
| Qp | 15.95 [14.93; 17.11] | 21.02 [19.72; 22.36] |
| prev | 19.46 [18.02; 21.13] | 26.50 [24.62; 28.53] |
| prog | 16.48 [15.18; 18.03] | 23.06 [21.46; 24.97] |
| Q − P (pp) | -0.02 [-0.06; +0.03] | -0.06 [-0.11; -0.01] |
| Q − prev (pp) | -3.56 [-4.55; -2.53] | -5.58 [-6.78; -4.32] |
| Q − prog (pp) | -0.58 [-1.55; +0.26] | -2.13 [-3.32; -1.11] |
| P − prog (pp) | -0.56 [-1.53; +0.28] | -2.08 [-3.26; -1.07] |

*sem corte*

10115 horas em 641 dias.

| método | NMAE % cap. | NRMSE % cap. |
|---|---|---|
| P | 16.01 [15.54; 16.58] | 20.15 [19.56; 20.82] |
| Q | 16.04 [15.57; 16.62] | 20.18 [19.58; 20.87] |
| Qp | 16.01 [15.54; 16.58] | 20.15 [19.55; 20.83] |
| prev | 16.22 [15.65; 16.80] | 20.74 [20.07; 21.44] |
| prog | 16.41 [15.84; 17.02] | 21.06 [20.37; 21.77] |
| Q − P (pp) | +0.03 [+0.00; +0.06] | +0.03 [+0.00; +0.07] |
| Q − prev (pp) | -0.18 [-0.54; +0.21] | -0.56 [-1.05; -0.09] |
| Q − prog (pp) | -0.37 [-0.72; +0.02] | -0.87 [-1.37; -0.39] |
| P − prog (pp) | -0.40 [-0.75; -0.01] | -0.91 [-1.39; -0.43] |

**Malhadinha** (saída entregue; CRPS completo e RMSE da mediana da grade em MW)

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|
| P | 2.663 | 4.858 | 0.534 | 0.807 | 11.6 | 0.0603 |
| Pw | 2.667 | 4.864 | 0.533 | 0.806 | 11.6 | 0.0589 |
| Q | 2.662 | 4.855 | 0.534 | 0.806 | 11.5 | 0.0587 |
| Qp | 2.664 | 4.859 | 0.533 | 0.806 | 11.6 | 0.0593 |
| Q8 | 2.659 | 4.852 | 0.534 | 0.807 | 11.6 | 0.0607 |
| P_L | 2.744 | 5.014 | 0.522 | 0.804 | 11.9 | 0.0511 |
| Q_L | 2.723 | 4.984 | 0.523 | 0.806 | 11.8 | 0.0522 |

| comparação | CRPS | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2026 |
|---|---|---|---|---|---|
| Q vs P | +0.06 % [-0.11; +0.26] | -0.06 % [-0.23; +0.10] | +0.24 % [-0.11; +0.67] | +0.06 % [-0.09; +0.24] | +0.19 % [-0.15; +0.62] |
| Q vs Qp | +0.09 % [-0.09; +0.28] | -0.04 % [-0.25; +0.17] | +0.28 % [-0.05; +0.64] | +0.08 % [-0.08; +0.25] | +0.29 % [-0.03; +0.66] |
| Q vs Pw | +0.21 % [+0.07; +0.39] | +0.06 % [-0.09; +0.19] | +0.44 % [+0.12; +0.81] | +0.17 % [+0.04; +0.32] | +0.40 % [+0.08; +0.77] |
| Pw vs P | -0.15 % [-0.24; -0.06] | -0.12 % [-0.22; -0.01] | -0.20 % [-0.35; -0.03] | -0.11 % [-0.18; -0.03] | -0.22 % [-0.34; -0.04] |
| Q8 vs P | +0.16 % [+0.05; +0.27] | +0.03 % [-0.10; +0.16] | +0.34 % [+0.16; +0.57] | +0.14 % [+0.04; +0.24] | +0.30 % [+0.12; +0.49] |
| Qp vs P | -0.03 % [-0.15; +0.12] | -0.02 % [-0.20; +0.19] | -0.05 % [-0.16; +0.10] | -0.02 % [-0.14; +0.11] | -0.11 % [-0.23; +0.05] |
| Q_L vs P_L | +0.79 % [+0.26; +1.36] | +0.20 % [-0.50; +0.81] | +1.65 % [+0.81; +2.72] | +0.60 % [+0.14; +1.09] | +1.33 % [+0.56; +2.28] |

Importância no último ajuste de Q (39 colunas): `wind_speed_100m_idx_n` 0.5 % (posição 28), `wind_speed_100m_idx_c` 0.5 % (posição 31), `wind_speed_100m_idx_s` 0.6 % (posição 25), `ifs_wind_speed_100m_idx_n` 1.4 % (posição 13), `ifs_wind_speed_100m_idx_c` 0.7 % (posição 24), `ifs_wind_speed_100m_idx_s` 0.6 % (posição 26), `icon_wind_speed_100m_idx_n` 0.2 % (posição 37), `icon_wind_speed_100m_idx_c` 0.7 % (posição 22), `icon_wind_speed_100m_idx_s` 0.3 % (posição 33).

Métricas padrão, Malhadinha (q50 = mediana da grade entregue; capacidade 23.1 MW; IC de bloco de 7 dias):

*todas as horas*

15390 horas em 645 dias.

| método | NMAE % cap. | NRMSE % cap. |
|---|---|---|
| P | 16.35 [15.64; 17.23] | 21.02 [20.21; 22.03] |
| Q | 16.33 [15.64; 17.22] | 21.01 [20.19; 22.01] |
| Qp | 16.34 [15.63; 17.21] | 21.03 [20.22; 22.04] |
| prev | 19.47 [18.73; 20.47] | 24.98 [24.05; 26.19] |
| prog | 18.60 [17.84; 19.60] | 24.21 [23.27; 25.42] |
| Q − P (pp) | -0.02 [-0.05; +0.01] | -0.01 [-0.05; +0.02] |
| Q − prev (pp) | -3.14 [-3.85; -2.48] | -3.97 [-4.72; -3.28] |
| Q − prog (pp) | -2.27 [-2.94; -1.62] | -3.20 [-3.95; -2.50] |
| P − prog (pp) | -2.25 [-2.92; -1.61] | -3.18 [-3.93; -2.50] |

*com corte*

4949 horas em 539 dias.

| método | NMAE % cap. | NRMSE % cap. |
|---|---|---|
| P | 15.57 [14.22; 17.05] | 20.86 [19.22; 22.61] |
| Q | 15.49 [14.11; 16.98] | 20.77 [19.11; 22.54] |
| Qp | 15.56 [14.21; 17.04] | 20.86 [19.22; 22.63] |
| prev | 18.22 [16.43; 20.45] | 24.71 [22.46; 27.26] |
| prog | 14.97 [13.30; 17.03] | 21.37 [19.06; 24.07] |
| Q − P (pp) | -0.08 [-0.16; -0.01] | -0.09 [-0.18; -0.00] |
| Q − prev (pp) | -2.72 [-4.05; -1.56] | -3.94 [-5.41; -2.48] |
| Q − prog (pp) | +0.52 [-0.47; +1.48] | -0.60 [-1.95; +0.71] |
| P − prog (pp) | +0.60 [-0.38; +1.57] | -0.51 [-1.87; +0.84] |

*sem corte*

10441 horas em 641 dias.

| método | NMAE % cap. | NRMSE % cap. |
|---|---|---|
| P | 16.71 [15.97; 17.60] | 21.10 [20.23; 22.10] |
| Q | 16.73 [15.98; 17.62] | 21.12 [20.25; 22.12] |
| Qp | 16.71 [15.97; 17.60] | 21.10 [20.23; 22.10] |
| prev | 20.07 [19.23; 21.22] | 25.10 [24.06; 26.44] |
| prog | 20.31 [19.49; 21.47] | 25.44 [24.41; 26.74] |
| Q − P (pp) | +0.01 [-0.01; +0.04] | +0.02 [-0.01; +0.05] |
| Q − prev (pp) | -3.34 [-4.34; -2.48] | -3.98 [-5.06; -3.03] |
| Q − prog (pp) | -3.59 [-4.58; -2.74] | -4.32 [-5.42; -3.34] |
| P − prog (pp) | -3.60 [-4.60; -2.76] | -4.34 [-5.43; -3.37] |

### Portão G106

| item | vale? |
|---|---|
| 1 CRPS de Q contra P com IC > 0 (Cacimbas) | **não vale** |
| 2 Q contra Qp com IC > 0 | **não vale** |
| 3 item 6: Q contra P em 2026 ≥ 0 | **não vale** |
| 4 RMSE da mediana de Q contra P ≥ 0 | **não vale** |
| 5 cobertura de Q 0,80 ± 0,03 | vale |
| 6 controle Malhadinha (Q contra P: pontual ≥ 0 e limite inferior ≥ −0,5 %, CRPS e RMSE) | vale |
| 7 igualdade (P = caches de produção, mistura bit a bit, NaN ≤ 3 %) | vale |

**Resultado de G106:** **não vale**: a variante fica **descritiva**, nada é emitido nem declarado.

<!-- G106 {"family": false, "holds": false, "items": {"1_crps": false, "2_placebo": false, "3_2026": false, "4_rmse": false, "5_cover": true, "6_control": true, "7_equality": true}} -->

### Família de Holm (relato)

Recorte 2026, Cacimbas, Q contra P: CRPS -0.07 % [-0.33; +0.18], RMSE -0.08 % [-0.28; +0.11] → não entra na família.

## Desvio do pré-registro

Escrito em 2026-10-24, **antes** de qualquer número do portão (o código e os testes só rodaram em mundos sintéticos), no mesmo commit do código. A seção "## Pré-registro" não muda (sha256 `3c9bc294daf8…af8c34`). São leituras que o texto deixou ao código; nenhuma muda o método, as métricas, os braços ou o portão.

1. **As linhas da perda do peso.** "Com os três quantis da mistura finitos" é lido como finitos nas 11 misturas da grade: todo `w` é medido nas mesmas linhas.
2. **A borda esquerda da janela.** É um filtro de linhas (dia de emissão ≥ 2024-10-01); o viés de 14 dias das linhas dentro da janela lê o próprio passado, como em produção, então corromper o realizado de antes de 2024-10-01 pode mudar a perda pela correção do viés (no dado real não há linhas da walk-forward antes de 2024-10-01). O teste 4 corrompe só o lado do futuro e confere a borda esquerda pela contagem de dias da janela.
3. **Os índices sintéticos dos testes.** No mundo da H86 os 9 índices sintéticos carregam o vento verdadeiro com menos ruído que o NWP do quadro, para o LightGBM usá-los: com índices tão ruidosos quanto o NWP, um defeito injetado (o índice do dia seguinte) passava no teste 2 porque o modelo não lia as colunas.
4. **A igualdade da mistura** (item 7) também roda no dado real, sobre o LightGBM de P, além do teste.
5. **Defeitos injetados**, cada um visto vermelho no teste que o cobre e depois revertido: janela do peso até o fim do próprio mês; índice do dia seguinte no `attach`; cache dos índices lido um dia adiantado; um só peso em todos os meses; desempate sem arredondar; sem a borda de 2024-10-01; sem o piso de 28 dias; controle sem o ponto ≥ 0; Q sem os índices.
6. **Os ajustes salvos.** As walk-forwards de P, Q e Qp ficam em `data/processed/plants_points/<usina>_raws.pkl` (fora do git) para refazer o relatório (`--reuse`) sem reajustar; com `--reuse`, P é refeito e conferido contra o salvo.

## Leitura do resultado (2026-10-24, depois do número)

Descritiva; não muda o método nem o portão.

1. **Nulo na saída entregue.** Na Cacimbas, Q contra P: CRPS completo −0,05 % [−0,19; +0,09], contra o placebo Qp +0,02 % [−0,18; +0,20], 2026 −0,07 %, RMSE da mediana −0,01 %. **G106 não vale** (itens 1 a 4 falham); a variante fica descritiva. A Malhadinha não piora (Q contra P +0,06 % [−0,11; +0,26], RMSE +0,06 %).
2. **Desta vez a diluição não explica o nulo.** O LightGBM sozinho com os índices (Q_L contra P_L) ganha só +0,31 % [−0,06; +0,80] na Cacimbas (2025 +0,52 %, 2026 +0,00 %), abaixo dos +1,14 % dos 4 momentos do IFS ENS da H86 e dos +1,21 % da H99. As 9 colunas somam cerca de 4,8 % do ganho no último ajuste de Q (a maior, `idx_s` do GFS, em 15º lugar), e a correlação delas com a geração (0,11 a 0,31) fica abaixo da do vento do próprio ponto da usina (0,37 a 0,57). As duas usinas ficam no norte do Ceará, fora das três regiões dos índices: o que o NE agregado ganha (representatividade da frota) não existe numa usina, e a coerência sinótica entre regiões rende pouco além do NWP no ponto. Era o risco escrito no pré-registro.
3. **O peso mês a mês piorou um pouco.** Pw contra P (só a regra do peso, sem índices): −0,09 % [−0,18; −0,01] na Cacimbas e −0,15 % [−0,24; −0,06] na Malhadinha. A regra escolheu pesos entre 0,5 e 0,9 que mudam de mês para mês (Cacimbas, Pw: 0,8 em 11 de 22 meses pontuados; Qp: 0,9 em 14), e as diferenças de pinball que os decidem são pequenas: a opção (a) na forma expansiva persegue ruído nas usinas. Com o peso de produção, Q8 contra P dá +0,04 % [−0,04; +0,14] na Cacimbas.
4. **Malhadinha, só descritivo:** Q8 contra P +0,16 % [+0,05; +0,27], Q_L contra P_L +0,79 % [+0,26; +1,36] (2026 +1,65 %), Q contra Pw +0,21 % [+0,07; +0,39]. É o controle, visto depois do número, sem placebo que o separe (Q contra Qp +0,09 % [−0,09; +0,28]); não sustenta nada e seria registro novo.
5. **Métricas padrão:** na Cacimbas Q tem NMAE de 15,99 % da capacidade contra 16,44 % do `prog` do ONS (Q − prog −0,44 pp [−0,81; −0,05]) e 17,33 % do `prev`; com corte Q − prog −0,58 pp [−1,55; +0,26], sem corte −0,37 pp [−0,72; +0,02]; Q − P fica em ±0,06 pp nos três recortes. Na Malhadinha Q − prog é −2,27 pp no total e +0,52 pp [−0,47; +1,48] nas horas com corte (o `prog` do ONS, que embute o corte, empata ali).
6. **Determinismo:** uma segunda execução completa (2026-10-24, 20:51..21:16 BRT) reproduziu `data/processed/plants_points/gate.json` byte a byte (sha256 `d92943318c81…10b8ece`) e esta seção "Resultado" idêntica. Carga média da máquina durante as execuções: 3,4 a 5,4 (12 núcleos; a emissão de produção das 20:25 rodou junto da primeira).
