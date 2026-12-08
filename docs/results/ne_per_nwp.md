# Um LightGBM por NWP e a média dos quantis no NE (H91)

## Pré-registro

Escrito em 2026-10-24 **antes** de qualquer código de estudo e de qualquer número desta hipótese. Nenhum modelo de um NWP só foi ajustado no NE nesta receita, e nenhum CRPS, RMSE, cobertura, PIT, NMAE ou ganho de qualquer braço definido abaixo foi calculado. Os únicos números vistos são os já registrados em `standard_metrics.md` (H89), `multi_nwp.md` e `multi_nwp_extend.md` (H11), citados abaixo. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 6 e 7). A promoção só pode vir do placar prospectivo (`scripts/shadow.py scoreboard`), com n ≥ 90 dias de emissão. Este documento entra num commit **sozinho** (item 7), antes do código. Regra do sha256 do texto: da linha `## Pré-registro` até a linha anterior a `## Resultado` ou a `## Desvio do pré-registro` (a primeira que houver, ou o fim do arquivo), sem as quebras de linha finais (`algo_gate.prereg_sha`).

O estudo tem uma só parte, **H91a**, retrospectiva e de desenvolvimento, que decide só se a combinação vira candidata a sombra. Uma sombra prospectiva pediria o seu próprio pré-registro, por quem a declara (Tier 1).

### Origem da hipótese, e o que ela já viu

1. **A referência de fora.** Na H89 (`standard_metrics.md`), nas horas sem corte do NE agregado, o ONS (`val_previsao`) erra menos que nós: eólica NMAE 5,64 % da capacidade (nossa) contra 4,43 % (ONS); solar, horas de sol, 4,45 % contra 3,95 %. Kazmi & Tao (2022) põem o erro típico de D+1 de um parque agregado na mesma faixa.
2. **A receita de fora.** O vencedor do HEFTcom24 (equipe SVK, arXiv 2507.01579) treina um modelo **por NWP** e combina as saídas, em vez de concatenar as features de todos os NWPs num modelo só. A produção do NE concatena: GFS + ECMWF IFS 0,25° + ICON global como colunas de um único LightGBM quantílico (H11, `multi_nwp.md`, `multi_nwp_extend.md`, `scripts/operational_d1.py`, `data/operational/nwp_variants.json` → `ne.eol` e `ne.sol` = `["ecmwf_ifs025", "icon_global"]`).
3. **O que já foi testado e é diferente disto:** `sota_tournament_b.md` (EMOS/NGR por NWP nas usinas, mistura 50/50); H85 (`nwp_disagreement.md`, desacordo entre NWPs como feature, falhou); H77 (BOA online nas usinas, falhou). Aqui é o NE agregado, um LightGBM quantílico por NWP na receita de produção e uma combinação **estática** dos quantis.
4. **O que não foi visto:** nenhum modelo de um NWP só foi ajustado no NE com as features não-NWP de produção, e nenhuma combinação de quantis foi calculada.

### Hipótese

No NE agregado (eólica e solar), a média dos quantis q0.1, q0.5 e q0.9 (média de quantis, ou Vincentização) de quatro LightGBMs quantílicos — a produção conjunta P e três modelos de um NWP só (GFS, IFS, ICON), cada um com as mesmas features não-NWP da produção —, com pesos iguais e o conformal de produção por cima, reduz o CRPS completo da D+1 contra a produção, e o ganho vem da informação de cada NWP, não de tirar a média de quatro modelos quaisquer (placebo: os três modelos de um NWP trocados por modelos com as colunas NWP de outro dia).

### Séries

Células decisivas (**m = 2**): `ne_eol` e `ne_sol`. Emissão em D 13:00 BRT, alvo D+1 00 a 23 h, UTC−3 (Fortaleza). Sem série de controle (as usinas não entram).

### A receita (fixada aqui; mudar qualquer item é outro nome e outro registro)

1. **O quadro.** O quadro de produção da série (`operational_d1._multi_frames` com GFS + IFS + ICON, como em `recency_weights.ne_world`): as mesmas linhas para todos os braços, inclusive as lacunas de NWP já retiradas por `drop_nwp_gaps`. Os caches de NWP são lidos como estão (`NEML_NWP_OFFLINE=1`) e toda conexão de rede é recusada.
2. **Os modelos.** `models.d1.D1QuantileModel` com `_PARAMS` sem ajuste, treino em `operational_d1.walk_forward` (refit mensal desde 2024-10; treino: `issue_date` ≥ `NWP_TRAIN_START` e `target_time` ≤ `obs_cutoff(m)`). Os braços diferem só na lista de features:
   - **P**: as features de produção (`BASE_FEATURES` + as colunas `nwp_*` dos três NWPs nos sítios da tecnologia, `TECH_SITES`).
   - **Mg**: `BASE_FEATURES` + só as colunas do GFS (`data.operational.nwp_feature_names(sítio, "gfs_global")`).
   - **Mi**: `BASE_FEATURES` + só as do IFS (`"ecmwf_ifs025"`, prefixo `nwp_ifs_`).
   - **Mc**: `BASE_FEATURES` + só as do ICON (`"icon_global"`, prefixo `nwp_icon_`).
   As três listas de NWP são disjuntas e a sua união com `BASE_FEATURES` é a lista de P (verificado no código antes de treinar).
3. **A combinação.** Por linha e por nível k ∈ {0,1; 0,5; 0,9}, `q_k = Σ_j w_j · q_k^j` sobre os quantis **crus** (antes do conformal) dos membros j, em MW; depois os três valores da linha são **ordenados** (q0.1 ≤ q0.5 ≤ q0.9).
4. **A entrega.** Sobre os quantis combinados, o pós-processamento de produção da série, como em `recency_weights.deliver_ne`: o calibrador de produção (`CALIBRATOR["eol"]`, `CALIBRATOR["sol"]`) sobre os resíduos do **próprio braço** (`evaluation.probabilistic.dense_walk_forward`, grade alinhada de 99 níveis), e mediana, intervalo e grade recortados a [0, capacidade SIGA do dia de emissão]. Cada braço tem a sua própria caminhada do conformal (aquecimento a partir de 2024-10-01, como na produção).
5. **Parâmetros livres escolhidos com dados: 0** no braço primário C. O braço Cw escolhe 3 pesos (descritivo, fora do portão).

### Braços

Todos sobre as mesmas linhas (dia de emissão em 2025-01-01..2026-10-12, `y`, q50 e grade densa finitos em todos; solar com `clearsky_ghi` > 0).

- **P** = produção recalculada pelo mesmo código (`operational_d1.walk_forward`), que tem de reproduzir o cache de produção **bit a bit** (q0.1, q0.5 e q0.9 crus contra `operational_d1_preds_eol_b_mnwp.parquet` e `..._sol_b_mnwp.parquet`, |Δ| máx. **0**, nenhuma linha faltante; senão é defeito do estudo e o resultado não é lido).
- **Mg, Mi, Mc** = os modelos de um NWP só, entregues com o calibrador de produção (descritivos, um a um).
- **C** (primário) = média com pesos iguais (1/4 cada) de P, Mg, Mi e Mc.
- **C3** (descritivo) = média com pesos iguais (1/3) de Mg, Mi e Mc, sem P (a forma do HEFTcom24).
- **Cw** (descritivo) = média ponderada de P, Mg, Mi e Mc com os pesos escolhidos **só em 2024**: há previsões fora da amostra de 2024 (o walk-forward começa em 2024-10, aquecimento do conformal), então o braço entra. Pesos na grade do simplex com passo 0,05 (os quatro pesos múltiplos de 0,05, somando 1; 1771 vetores), um vetor por série para os três níveis, que minimiza a perda de pinball média dos três níveis dos quantis crus combinados e ordenados (MW) nas linhas com `y` observado e dia de emissão em 2024-10-01..2024-12-31 (solar: `clearsky_ghi` > 0); empate: o primeiro vetor na ordem lexicográfica crescente de (w_P, w_Mg, w_Mi, w_Mc) em vigésimos. Os pesos ficam fixos de 2025-01-01 em diante. Ressalva declarada: só três meses (outubro a dezembro, estação de vento forte e céu claro) escolhem os pesos.
- **Cp** (placebo) = C com Mg, Mi e Mc trocados por **Mg′, Mi′ e Mc′**: a mesma receita de cada um, mas as colunas NWP do modelo na linha (D, h) são as da linha (D − 7 dias, h) do mesmo quadro (o mesmo NWP, uma semana antes; se o dia D − 7 não estiver no quadro, o último dia anterior a ele que estiver, na mesma hora), no treino e no teste. P fica como está. As linhas sem nenhum dia de origem (os primeiros dias do arquivo de NWP, todos anteriores a 2024-10) saem do treino desses modelos. A defasagem de 7 dias (fixada aqui, não escolhida com dados) só usa o passado, mantém a sazonalidade e o dia da semana e quebra a informação do dia; se sobrar informação do tempo de uma semana antes, o placebo fica mais forte, o que torna o teste C contra Cp conservador.

### H91a: retrospectiva (desenvolvimento, sem veredito)

#### Janela e métricas

Dias de emissão **2025-01-01..2026-10-12**, walk-forward com refit mensal (nenhum ajuste vê o mês que pontua).

- **Primária:** ganho relativo do **CRPS completo** (99 níveis, grade alinhada) de C contra P, `1 − CRPS_C / CRPS_P`, IC de bloco móvel de 7 dias (1000 sorteios, semente 0, `algo_gate.block_skill_ci`) a **97,5 %** (Holm com m = 2, na forma de intervalos: as duas séries são testadas a 97,5 %; se uma passar, a outra é testada a 95 %; se nenhuma passar a 97,5 %, nenhuma passa). O IC de 95 % é reportado ao lado.
- **Secundárias:** ganho do RMSE da mediana da grade (IC 95 %, `models.d1.block_bootstrap_skill`); cobertura do intervalo de 80 % entregue; largura; P(y ≤ q50); PIT de 10 classes (desvio máximo para 0,10); por ano; C contra Cp (CRPS, IC 97,5 %).
- **Descritivas (não decidem):** Mg, Mi, Mc, C3 e Cw contra P e contra C; os pesos de Cw; a correlação entre os erros da mediana crua de P, Mg, Mi e Mc (diversidade dos membros).
- **Definição padrão (descritiva, reusa `scripts/experiments/standard_metrics.py`):** NMAE e NRMSE em % da capacidade no momento (curva ANEEL SIGA, `standard_metrics.siga_capacity`) da mediana da grade de P, C, Mg, Mi, Mc, C3 e Cw e do ONS `val_previsao` e `val_programado` (`standard_metrics.ne_ons`, mapeamento congelado da H61), nas linhas pontuadas em que o ONS existe, em todas as horas pontuadas, com corte e sem corte (`standard_metrics.cut_state`, corte > 1 % da capacidade), com IC 95 % de bloco de 7 dias e as diferenças C − P, C − `val_previsao` e C − `val_programado` (`standard_metrics.score` / `level_ci`).
- **Custo:** o tempo de parede de cada walk-forward (todos os ajustes mensais) e o tempo médio por ajuste mensal de P, Mg, Mi e Mc, com a carga média da máquina (`os.getloadavg`) no início e no fim; a projeção é o refit mensal de produção com três modelos a mais por série. Medido numa máquina compartilhada (a emissão de produção e outras frentes rodam ao lado), com `nice -n 15` e 3 threads; o número é ordem de grandeza, não benchmark.

#### Portão G91 (vira candidata a sombra?)

Calculado por `scripts/experiments/ne_per_nwp.py --stage describe`, a criar depois do commit deste registro. Vale para a série s (`ne_eol`, `ne_sol`) se, ao mesmo tempo:

1. **CRPS completo contra a produção:** ganho de C contra P com limite inferior do IC > 0, no nível de Holm da série (97,5 % ou 95 %, acima);
2. **Placebo:** ganho de CRPS de C contra Cp com limite inferior do IC de 97,5 % > 0;
3. **Item 6:** estimativa pontual do ganho de CRPS de C contra P em 2026-01-01..2026-10-12 ≥ 0;
4. **RMSE da mediana:** ganho pontual de C contra P ≥ 0;
5. **Calibração:** cobertura do intervalo de 80 % entregue de C em **0,80 ± 0,02**;
6. **Igualdade:** P reproduz o cache de produção da série (|Δ| máx. 0, sem linha faltante).

Não há ganho mínimo além do IC > 0. Se G91 vale em s, a combinação C é **candidata a sombra** em s (rótulo máximo; nada é declarado por este estudo). Se não vale, fica **descritiva**. O resultado é gravado na seção "Resultado" por commit, antes de qualquer declaração.

### Vazamento: testes exigidos antes de qualquer número

Todos vistos primeiro em vermelho (defeito injetado) e depois em verde, em `tests/experiments/test_ne_per_nwp.py`:

1. **Envenenamento do futuro.** Num quadro sintético, mudar o `y` e todas as features das linhas com `target_time` > `obs_cutoff(m)` e das linhas de dias de emissão posteriores ao mês m não muda as previsões do mês m de P, de um modelo de um NWP só, de um modelo placebo nem da combinação (tolerância zero). Controle vermelho: um walk-forward sem o filtro `target_time ≤ corte` é apanhado.
2. **O placebo só olha o passado.** A coluna deslocada da linha (D, h) é a da linha (D − 7, h); mudar as linhas com dia de emissão > D − 7 não a muda. Controle vermelho: o deslocamento de −7 dias (o futuro) é apanhado.
3. **Oráculo da média de quantis.** Valores calculados à mão (literais no teste, não recalculados pela fórmula do código): a média com pesos iguais de quatro membros, uma média ponderada, e uma linha cujos quantis combinados se cruzam e saem ordenados.
4. **Oráculo dos pesos de Cw.** Um caso feito à mão cujo minimizador é conhecido (um membro perfeito recebe peso 1); mudar as linhas de 2025 em diante não muda os pesos.
5. **Partição das features.** As três listas de um NWP só têm colunas NWP disjuntas, cada uma é `BASE_FEATURES` mais as colunas do seu modelo, e a união é a lista de P.

### Família de Holm da promoção (política do ledger, item 6)

A incumbente equivalente é a produção de cada série; não há sombra de combinação por NWP. C só entra na família de promoção se vencer P no recorte 2026-01-01..2026-10-12 com IC 95 % de bloco de 7 dias > 0 em CRPS completo **e** em RMSE da mediana (o recorte é desenvolvimento já visto por outros diagnósticos, declarado). Entrando, m = 11 passa a 11 + (nº de células que entram); sem isso, C fica descritiva e m não muda. Este estudo só relata; quem declara é o Tier 1.

### O que NÃO conta como evidência

Qualquer métrica de 2025-01-01..2026-10-12 (inclusive o G91); Mg, Mi, Mc, C3, Cw, os recortes por ano e por estado de corte e a definição padrão (descrevem, não decidem); qualquer variante derivada depois de ver resultado (outros pesos, pesos por hora, por nível ou por estação, empilhamento aprendido, outra defasagem do placebo, modelos de um NWP com hiperparâmetros próprios, mais NWPs): é outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda `src/`, `config/`, os workflows, o site, `forecast_daily`, a receita ou o calibrador de produção, nem nenhum artefato de `data/operational/`. Os modelos por NWP vivem só no script do estudo. Não declara sombra e não aparece no site, nos endpoints nem em produto nenhum. Não lê o Open-Meteo pela rede.

### Fora do escopo

As usinas (Cacimbas, Malhadinha); o AIFS e o IFS de 9 km; o IFS ENS (H76) nos modelos por NWP; pesos online (H77) e EMOS por NWP (`sota_tournament_b.md`); empilhamento aprendido em 2025–2026; a semana e a manhã.

### Leituras que o registro deixa ao código

- O nome dos arquivos de saída (`data/processed/ne_per_nwp/`) e do `gate.json`.
- A forma exata do relato da definição padrão (quais colunas da tabela) e do relato de custo.
- O tratamento de dias ausentes no deslocamento do placebo além do que está escrito acima.

### Como rodar (a criar depois do commit deste registro)

```
NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 .venv/bin/python scripts/experiments/ne_per_nwp.py --stage describe
```

## Resultado

Gerado por `scripts/experiments/ne_per_nwp.py --stage describe` em 2026-10-24. Período de **desenvolvimento** (dias de emissão 2025-01-01..2026-10-12): estes números decidem só se a combinação vira candidata a sombra (portão G91), **não têm poder de veredito**, não promovem nada e não entram em nenhum produto. Os testes do pré-registro (`tests/experiments/test_ne_per_nwp.py`) passaram, vistos vermelhos com defeito injetado e depois verdes, antes de qualquer número. Caches de NWP lidos como estão (`NEML_NWP_OFFLINE=1`) e toda conexão de rede recusada.

### Verificações

- NE eólica: 15414 horas pontuadas em 646 dias de emissão; P contra o cache de produção: 17622 linhas, 0 faltantes, max |Δ| = 0.00e+00; features: P 60, Mg 30, Mi 30, Mc 30.
- NE solar: 7738 horas pontuadas em 646 dias de emissão; P contra o cache de produção: 17622 linhas, 0 faltantes, max |Δ| = 0.00e+00; features: P 60, Mg 30, Mi 30, Mc 30.

### Braços (CRPS completo em MW; RMSE da mediana da grade em MW; cobertura do intervalo entregue)

**NE eólica**

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|---|
| P | 1121.7 | 2106.9 | 0,614 | 0,803 | 0,803 | 5032 | 0,0380 |
| Mg | 1244.3 | 2330.2 | 0,632 | 0,801 | 0,801 | 5555 | 0,0423 |
| Mi | 1165.7 | 2180.6 | 0,613 | 0,804 | 0,804 | 5200 | 0,0397 |
| Mc | 1198.7 | 2242.7 | 0,607 | 0,802 | 0,802 | 5405 | 0,0325 |
| C | 1120.6 | 2101.7 | 0,622 | 0,803 | 0,803 | 5014 | 0,0427 |
| C3 | 1133.4 | 2122.9 | 0,622 | 0,802 | 0,802 | 5065 | 0,0458 |
| Cw | 1114.7 | 2092.2 | 0,620 | 0,803 | 0,803 | 4960 | 0,0405 |
| Cp | 1376.5 | 2572.1 | 0,595 | 0,803 | 0,803 | 6251 | 0,0320 |

Pesos de Cw (escolhidos em 2208 horas de 2024-10-01..2024-12-31): P 0,50, Mg 0,15, Mi 0,30, Mc 0,05.

Correlação dos erros da mediana crua (y − q0.5) nas horas pontuadas: P–Mg 0,866; P–Mi 0,920; P–Mc 0,899; Mg–Mi 0,817; Mg–Mc 0,815; Mi–Mc 0,830.

**NE solar**

| braço | CRPS | RMSE q50 | P(y ≤ q50) | cobertura | cobertura_g | largura | PIT desvio máx. |
|---|---|---|---|---|---|---|---|
| P | 495.0 | 937.6 | 0,487 | 0,800 | 0,800 | 2244 | 0,0077 |
| Mg | 504.3 | 954.5 | 0,500 | 0,800 | 0,800 | 2307 | 0,0080 |
| Mi | 504.1 | 946.3 | 0,482 | 0,800 | 0,800 | 2302 | 0,0104 |
| Mc | 503.0 | 954.1 | 0,500 | 0,798 | 0,798 | 2304 | 0,0102 |
| C | 488.6 | 926.9 | 0,491 | 0,799 | 0,799 | 2222 | 0,0076 |
| C3 | 490.2 | 928.1 | 0,493 | 0,799 | 0,799 | 2244 | 0,0116 |
| Cw | 492.9 | 934.4 | 0,488 | 0,801 | 0,801 | 2238 | 0,0083 |
| Cp | 542.6 | 1025.0 | 0,498 | 0,795 | 0,795 | 2493 | 0,0088 |

Pesos de Cw (escolhidos em 1196 horas de 2024-10-01..2024-12-31): P 0,85, Mg 0,15, Mi 0,00, Mc 0,00.

Correlação dos erros da mediana crua (y − q0.5) nas horas pontuadas: P–Mg 0,953; P–Mi 0,954; P–Mc 0,960; Mg–Mi 0,926; Mg–Mc 0,922; Mi–Mc 0,934.

### Ganhos de CRPS completo (IC 97,5 % de bloco de 7 dias; IC de 95 % ao lado) e de RMSE da mediana (IC 95 %)

**NE eólica**

| comparação | CRPS (97,5 %) | CRPS (95 %) | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2025 | RMSE 2026 |
|---|---|---|---|---|---|---|---|
| C vs P | +0,10 % [-1,43; +1,41] | +0,10 % [-1,30; +1,30] | +0,34 % | -0,24 % | +0,25 % [-1,19; +1,50] | +0,52 % | -0,14 % |
| C vs Cp | +18,59 % [+13,85; +22,70] | +18,59 % [+14,70; +22,21] | +17,45 % | +20,14 % | +18,29 % [+13,48; +22,52] | +17,57 % | +19,29 % |
| Cp vs P | -22,72 % [-30,55; -15,28] | -22,72 % [-29,66; -16,07] | -20,73 % | -25,52 % | -22,08 % [-29,89; -14,32] | -20,68 % | -24,08 % |
| Mg vs P | -10,93 % [-14,60; -7,61] | -10,93 % [-14,13; -7,97] | -9,43 % | -13,04 % | -10,60 % [-14,16; -7,29] | -10,24 % | -11,12 % |
| Mi vs P | -3,92 % [-6,59; -1,63] | -3,92 % [-6,13; -1,87] | -2,97 % | -5,27 % | -3,50 % [-5,98; -1,20] | -2,89 % | -4,38 % |
| Mc vs P | -6,86 % [-8,93; -4,46] | -6,86 % [-8,68; -4,76] | -6,13 % | -7,88 % | -6,45 % [-8,73; -4,12] | -4,99 % | -8,51 % |
| C3 vs P | -1,04 % [-3,07; +0,80] | -1,04 % [-2,86; +0,60] | -0,58 % | -1,69 % | -0,76 % [-2,73; +0,96] | -0,29 % | -1,43 % |
| C3 vs C | -1,14 % [-1,66; -0,64] | -1,14 % [-1,58; -0,69] | -0,92 % | -1,44 % | -1,01 % [-1,49; -0,55] | -0,81 % | -1,28 % |
| Cw vs P | +0,63 % [-0,50; +1,54] | +0,63 % [-0,33; +1,44] | +0,73 % | +0,48 % | +0,70 % [-0,28; +1,57] | +0,75 % | +0,63 % |
| Cw vs C | +0,53 % [-0,18; +1,16] | +0,53 % [-0,06; +1,09] | +0,39 % | +0,72 % | +0,45 % [-0,18; +1,11] | +0,23 % | +0,77 % |

**NE solar**

| comparação | CRPS (97,5 %) | CRPS (95 %) | CRPS 2025 | CRPS 2026 | RMSE q50 | RMSE 2025 | RMSE 2026 |
|---|---|---|---|---|---|---|---|
| C vs P | +1,30 % [+0,52; +2,03] | +1,30 % [+0,61; +1,94] | +0,54 % | +2,24 % | +1,15 % [+0,46; +1,77] | +0,45 % | +1,91 % |
| C vs Cp | +9,96 % [+6,99; +13,01] | +9,96 % [+7,32; +12,62] | +9,80 % | +10,15 % | +9,57 % [+6,65; +12,36] | +10,51 % | +8,48 % |
| Cp vs P | -9,61 % [-13,62; -5,92] | -9,61 % [-13,15; -6,26] | -10,26 % | -8,80 % | -9,32 % [-13,06; -5,83] | -11,24 % | -7,19 % |
| Mg vs P | -1,88 % [-3,55; -0,28] | -1,88 % [-3,33; -0,49] | -1,94 % | -1,81 % | -1,80 % [-3,23; -0,46] | -1,76 % | -1,84 % |
| Mi vs P | -1,83 % [-3,16; -0,26] | -1,83 % [-3,07; -0,49] | -3,43 % | +0,12 % | -0,92 % [-2,27; +0,44] | -2,63 % | +0,96 % |
| Mc vs P | -1,62 % [-3,05; -0,38] | -1,62 % [-2,96; -0,55] | -2,87 % | -0,09 % | -1,76 % [-3,33; -0,42] | -2,99 % | -0,40 % |
| C3 vs P | +0,98 % [-0,06; +1,93] | +0,98 % [+0,07; +1,81] | -0,16 % | +2,37 % | +1,02 % [+0,10; +1,82] | +0,06 % | +2,06 % |
| C3 vs C | -0,33 % [-0,64; -0,05] | -0,33 % [-0,60; -0,10] | -0,70 % | +0,12 % | -0,13 % [-0,37; +0,08] | -0,39 % | +0,16 % |
| Cw vs P | +0,43 % [+0,17; +0,72] | +0,43 % [+0,21; +0,66] | +0,39 % | +0,48 % | +0,34 % [+0,13; +0,55] | +0,39 % | +0,30 % |
| Cw vs C | -0,88 % [-1,50; -0,20] | -0,88 % [-1,42; -0,32] | -0,15 % | -1,80 % | -0,81 % [-1,35; -0,24] | -0,06 % | -1,64 % |

### Portão G91

| item | NE eólica | NE solar |
|---|---|---|
| 1 CRPS de C contra P, IC > 0 (Holm) | não vale | vale |
| 2 C contra Cp, IC 97,5 % > 0 | vale | vale |
| 3 item 6: ganho em 2026 ≥ 0 | não vale | vale |
| 4 RMSE da mediana ≥ 0 | vale | vale |
| 5 cobertura 0,80 ± 0,02 | vale | vale |
| 6 P bit a bit com o cache | vale | vale |

- NE eólica: C contra P, CRPS +0,10 % [-1,43; +1,41] (IC 97,5 %), +0,10 % [-1,30; +1,30] (IC 95 %), nível de Holm 95 %; **G91 não vale**.
- NE solar: C contra P, CRPS +1,30 % [+0,52; +2,03] (IC 97,5 %), +1,30 % [+0,61; +1,94] (IC 95 %), nível de Holm 97,5 %; **G91 vale**.

**Resultado de G91:** **vale** em NE solar: a combinação C é **candidata a sombra** ali (rótulo máximo; nada declarado). Nas demais, fica descritiva.

<!-- G91 {"ne_eol": false, "ne_sol": true} -->

### Família de Holm da promoção (relato)

Recorte 2026-01-01..2026-10-12, IC 95 % de bloco de 7 dias, C contra P (a entrada pede G91 e os dois limites inferiores, de CRPS completo e de RMSE da mediana, > 0):

- NE eólica: CRPS -0,24 % [-2,48; +1,73], RMSE -0,14 % [-2,60; +1,89] → não entra na família.
- NE solar: CRPS +2,24 % [+1,11; +3,02], RMSE +1,91 % [+0,75; +2,80] → entra na família.

### Definição padrão (descritiva): NMAE e NRMSE em % da capacidade no momento, contra o ONS

Mediana da grade de cada braço, horas pontuadas em que o ONS existe (solar: `clearsky_ghi` > 0), capacidade ANEEL SIGA do dia-alvo, corte > 1 % da capacidade (`standard_metrics`), IC 95 % de bloco de 7 dias.

**NE eólica**

| horas | dias | métrica | P | C | Mg | Mi | Mc | C3 | Cw | ONS prev | ONS prog | C − P | C − prev | C − prog | P − prev |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| todas | 644 | NMAE | 5,08 [4,85; 5,35] | 5,08 [4,83; 5,35] | 5,60 [5,30; 5,92] | 5,29 [5,04; 5,56] | 5,41 [5,16; 5,69] | 5,13 [4,87; 5,41] | 5,06 [4,81; 5,32] | 5,71 [5,32; 6,14] | 3,61 [3,42; 3,80] | -0,00 [-0,07; +0,06] | -0,63 [-1,06; -0,16] | +1,47 [+1,20; +1,76] | -0,62 [-1,04; -0,17] |
| todas | 644 | NRMSE | 6,61 [6,30; 6,96] | 6,59 [6,28; 6,94] | 7,31 [6,91; 7,76] | 6,84 [6,51; 7,17] | 7,03 [6,69; 7,40] | 6,66 [6,33; 7,02] | 6,56 [6,25; 6,90] | 8,12 [7,47; 8,74] | 4,75 [4,49; 4,99] | -0,02 [-0,10; +0,07] | -1,53 [-2,15; -0,86] | +1,84 [+1,48; +2,23] | -1,51 [-2,10; -0,85] |
| com corte | 602 | NMAE | 4,82 [4,56; 5,14] | 4,72 [4,46; 5,02] | 5,05 [4,78; 5,38] | 4,94 [4,70; 5,21] | 5,05 [4,77; 5,35] | 4,73 [4,48; 5,04] | 4,74 [4,49; 5,04] | 6,31 [5,81; 6,84] | 3,24 [3,07; 3,42] | -0,10 [-0,16; -0,04] | -1,59 [-2,08; -1,11] | +1,48 [+1,17; +1,81] | -1,49 [-1,96; -1,01] |
| com corte | 602 | NRMSE | 6,39 [6,01; 6,78] | 6,21 [5,86; 6,59] | 6,63 [6,25; 7,08] | 6,44 [6,13; 6,78] | 6,61 [6,23; 7,01] | 6,21 [5,87; 6,59] | 6,25 [5,89; 6,61] | 9,04 [8,34; 9,79] | 4,26 [4,04; 4,51] | -0,17 [-0,25; -0,09] | -2,83 [-3,49; -2,16] | +1,96 [+1,54; +2,38] | -2,66 [-3,30; -2,01] |
| sem corte | 461 | NMAE | 5,64 [5,33; 5,99] | 5,84 [5,47; 6,23] | 6,76 [6,27; 7,29] | 6,05 [5,68; 6,49] | 6,19 [5,81; 6,60] | 5,98 [5,60; 6,39] | 5,74 [5,39; 6,11] | 4,43 [4,14; 4,69] | 4,40 [4,11; 4,66] | +0,20 [+0,08; +0,33] | +1,41 [+1,00; +1,86] | +1,44 [+1,05; +1,90] | +1,21 [+0,86; +1,61] |
| sem corte | 461 | NRMSE | 7,06 [6,67; 7,47] | 7,34 [6,89; 7,82] | 8,58 [7,96; 9,23] | 7,62 [7,17; 8,12] | 7,84 [7,33; 8,34] | 7,52 [7,05; 8,04] | 7,19 [6,78; 7,65] | 5,69 [5,29; 6,04] | 5,67 [5,26; 6,02] | +0,27 [+0,12; +0,43] | +1,65 [+1,16; +2,22] | +1,67 [+1,18; +2,25] | +1,37 [+0,95; +1,90] |

**NE solar**

| horas | dias | métrica | P | C | Mg | Mi | Mc | C3 | Cw | ONS prev | ONS prog | C − P | C − prev | C − prog | P − prev |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| todas | 644 | NMAE | 6,71 [6,41; 7,05] | 6,63 [6,30; 6,97] | 6,84 [6,52; 7,19] | 6,82 [6,51; 7,12] | 6,82 [6,47; 7,20] | 6,64 [6,31; 6,99] | 6,69 [6,37; 7,02] | 12,67 [11,72; 13,63] | 5,96 [5,70; 6,30] | -0,09 [-0,13; -0,03] | -6,04 [-7,08; -5,06] | +0,67 [+0,32; +0,95] | -5,96 [-6,98; -4,96] |
| todas | 644 | NRMSE | 9,03 [8,58; 9,52] | 8,94 [8,47; 9,43] | 9,19 [8,72; 9,70] | 9,13 [8,68; 9,56] | 9,21 [8,69; 9,80] | 8,95 [8,48; 9,45] | 9,00 [8,54; 9,49] | 18,22 [16,99; 19,38] | 8,07 [7,68; 8,54] | -0,09 [-0,15; -0,04] | -9,28 [-10,50; -8,04] | +0,87 [+0,40; +1,24] | -9,19 [-10,37; -7,93] |
| com corte | 618 | NMAE | 7,62 [7,23; 8,04] | 7,50 [7,10; 7,95] | 7,69 [7,29; 8,16] | 7,70 [7,33; 8,11] | 7,70 [7,28; 8,19] | 7,51 [7,09; 7,96] | 7,59 [7,20; 8,02] | 16,17 [15,10; 17,21] | 6,73 [6,38; 7,19] | -0,12 [-0,18; -0,05] | -8,66 [-9,70; -7,57] | +0,77 [+0,28; +1,19] | -8,54 [-9,60; -7,46] |
| com corte | 618 | NRMSE | 9,88 [9,34; 10,47] | 9,76 [9,21; 10,36] | 9,99 [9,45; 10,62] | 9,95 [9,43; 10,49] | 10,05 [9,45; 10,74] | 9,77 [9,21; 10,38] | 9,84 [9,29; 10,43] | 21,28 [20,04; 22,39] | 8,86 [8,35; 9,45] | -0,12 [-0,18; -0,05] | -11,52 [-12,63; -10,29] | +0,91 [+0,29; +1,42] | -11,40 [-12,54; -10,15] |
| sem corte | 626 | NMAE | 4,45 [3,99; 4,83] | 4,44 [3,98; 4,83] | 4,73 [4,23; 5,15] | 4,64 [4,16; 5,03] | 4,62 [4,15; 5,03] | 4,49 [4,01; 4,89] | 4,44 [3,99; 4,82] | 3,95 [3,65; 4,26] | 4,02 [3,70; 4,35] | -0,00 [-0,08; +0,07] | +0,49 [+0,20; +0,72] | +0,42 [+0,13; +0,67] | +0,50 [+0,22; +0,73] |
| sem corte | 626 | NRMSE | 6,43 [5,89; 6,85] | 6,43 [5,87; 6,84] | 6,80 [6,21; 7,27] | 6,68 [6,12; 7,09] | 6,65 [6,10; 7,10] | 6,48 [5,92; 6,90] | 6,42 [5,88; 6,85] | 5,52 [5,15; 5,90] | 5,64 [5,24; 6,05] | -0,00 [-0,10; +0,08] | +0,91 [+0,51; +1,20] | +0,79 [+0,35; +1,12] | +0,91 [+0,50; +1,25] |

### Custo (tempo de treino)

Tempo de parede do walk-forward inteiro (um ajuste por mês, três boosters em paralelo, `n_jobs` = 1 cada) com `nice -n 15` numa máquina compartilhada com a produção e outras frentes; ordem de grandeza, não benchmark.

| série | braço | features | ajustes | total (s) | por ajuste (s) |
|---|---|---|---|---|---|
| NE eólica | P | 60 | 25 | 21 | 0.8 |
| NE eólica | Mg | 30 | 25 | 11 | 0.4 |
| NE eólica | Mg' | 30 | 25 | 11 | 0.4 |
| NE eólica | Mi | 30 | 25 | 11 | 0.4 |
| NE eólica | Mi' | 30 | 25 | 11 | 0.4 |
| NE eólica | Mc | 30 | 25 | 11 | 0.4 |
| NE eólica | Mc' | 30 | 25 | 11 | 0.4 |
| NE solar | P | 60 | 25 | 19 | 0.7 |
| NE solar | Mg | 30 | 25 | 10 | 0.4 |
| NE solar | Mg' | 30 | 25 | 9 | 0.4 |
| NE solar | Mi | 30 | 25 | 9 | 0.4 |
| NE solar | Mi' | 30 | 25 | 9 | 0.4 |
| NE solar | Mc | 30 | 25 | 9 | 0.4 |
| NE solar | Mc' | 30 | 25 | 9 | 0.4 |

- NE eólica: carga média (1, 5, 15 min) no início 4.5, 4.7, 4.4 e no fim 5.8, 5.1, 4.6; os três modelos por NWP somam 1.3 s por ajuste mensal contra 0.8 s do P (1.55×).

- NE solar: carga média (1, 5, 15 min) no início 6.2, 5.2, 4.6 e no fim 5.6, 5.2, 4.7; os três modelos por NWP somam 1.1 s por ajuste mensal contra 0.7 s do P (1.52×).

### Reprodução

Duas execuções seguidas (`--stage describe`, 2026-10-24 12:46 e 12:50 BRT) dão `gate.json` idêntico em todas as métricas (só o tempo de parede e a carga média mudam). O P reproduz os números de P da H84 (CRPS 1121,7 e 495,0 MW; RMSE 2106,9 e 937,6 MW) e os da H89 na definição padrão (NMAE sem corte 5,64 % e 4,45 %; ONS 4,43 % e 3,95 %). Todas as horas pontuadas têm estado de corte conhecido (com + sem = todas). O aviso de falta do arquivo de corte solar de 2024-03 não toca a janela pontuada.

### Leitura (descritiva, não é veredito)

1. **NE solar: G91 vale (6 de 6).** C contra P, CRPS completo +1,30 % [+0,52; +2,03] (IC 97,5 %), RMSE da mediana +1,15 % [+0,46; +1,77], 2025 +0,54 % e 2026 +2,24 %, cobertura 0,799. No recorte de 2026 (item 6 da política) CRPS +2,24 % [+1,11; +3,02] e RMSE +1,91 % [+0,75; +2,80]: pelo critério do registro, a célula **entraria** na família de promoção se o Tier 1 declarar a sombra. O ganho cresce de 2025 para 2026.
2. **O ganho na solar é de diversidade, não de um NWP melhor.** Cada modelo de um NWP só perde de P (Mg −1,88 %, Mi −1,83 %, Mc −1,62 %), e a média dos quatro ganha; os erros da mediana têm correlação 0,92 a 0,96 entre si. C3 (sem P, a forma do HEFTcom24) fica em +0,98 % [−0,06; +1,93]. Cw, com os pesos de 2024-Q4 (P 0,85, Mg 0,15), rende só +0,43 % e perde de C (−0,88 % [−1,50; −0,20]): três meses de escolha não generalizam, e os pesos iguais vão melhor.
3. **Limite do placebo, declarado.** Cp (membros com as colunas NWP de D − 7) é muito mais fraco que P (−9,61 % na solar, −22,72 % na eólica). O item 2 exclui que o ganho venha de somar três LightGBMs quaisquer, mas **não** separa a informação de cada NWP de um efeito genérico de conjunto (quatro modelos treinados em subconjuntos disjuntos das colunas NWP, como um subespaço aleatório). A sombra prospectiva (se o Tier 1 a declarar) não distingue as duas leituras; um controle de subespaço (por exemplo, três modelos com 10 colunas NWP sorteadas dos três NWPs) seria outro registro.
4. **NE eólica: G91 não vale.** C contra P +0,10 % [−1,43; +1,41] (IC 97,5 %; testada a 95 % pelo Holm, depois da solar passar: [−1,30; +1,30]), 2026 −0,24 %. Os modelos de um NWP só são muito piores que o conjunto (Mg −10,93 %, Mi −3,92 %, Mc −6,86 %): na eólica o modelo conjunto aproveita o cruzamento entre os NWPs, e a média dilui isso. Cw (P 0,50, Mi 0,30) +0,63 % [−0,50; +1,54], descritivo.
5. **A distância até o ONS nas horas sem corte não fecha.** Solar sem corte: NMAE C 4,44 %, P 4,45 %, ONS 3,95 % (C − `val_previsao` +0,49 pp [+0,20; +0,72]); o ganho de C vem das horas com corte (−0,12 pp de NMAE contra P). Eólica sem corte: C fica **pior** que P (NMAE 5,84 % contra 5,64 %, +0,20 pp [+0,08; +0,33]) e o ONS em 4,43 %; com corte C ganha 0,10 pp. A hipótese de fora (HEFTcom24) não explica a diferença para o ONS no NE.
6. **Custo.** Os três modelos por NWP (30 features cada, contra 60 do P) somam cerca de 1,2 a 1,3 s por ajuste mensal por série, 1,5× o tempo do LightGBM do P (0,7 a 0,9 s), com carga média 3 a 7 na máquina. É desprezível perto do refit mensal de cerca de 2 h no runner, que este estudo não mede.

## Declaração da sombra (2026-10-24)

**Estado.** Declarada em 2026-10-24 depois da revisão do usuário, que escolheu a opção do registro: `family = true` ("Declarar na família"), m = 12, a partir de 2026-10-26. O texto desta seção foi escrito como rascunho no branch `h91b-sol-per-nwp-decl` e entrou na `main` no merge `cbfa1a3`; as opções e os prós e contras abaixo ficam como foram apresentados ao usuário.

**O que o registro decidiu, e é seguido.** A variante é o braço **C** (média igual, 1/4, dos quantis crus de P, Mg, Mi e Mc, cada linha ordenada, o calibrador de produção por cima, recorte em [0, capacidade]), só na série `ne_sol`, onde G91 valeu (6 de 6). Pela regra da "Família de Holm da promoção" deste registro, a checagem do item 6 contra a produção valeu em 2026-01-01..2026-10-12 (CRPS completo +2,24 % [+1,11; +3,02], RMSE da mediana +1,91 % [+0,75; +2,80], IC 95 %): a célula **entraria** na família, **m = 11 → 12**. Nada do período 2025-01-01..2026-10-12 tem poder de veredito.

**A explicação muda, a receita não.** A H94 (`ne_ensemble_control.md`) mostrou que o ganho de C na solar não se distingue de um conjunto genérico de quatro LightGBMs: C contra S (subespaço aleatório) +0,37 % [−0,08; +0,82], C contra B (bagging) +0,78 % [−0,15; +1,71], nenhuma rejeitada. A receita C continua valendo contra a produção; o que se testa prospectivamente é "a média de P com três modelos de um NWP vence a produção", **não** "cada NWP traz informação própria". A sombra não distingue as duas leituras e não as declara.

### Registro prospectivo (H91b), escrito antes de qualquer emissão

O registro não fixou as leituras abaixo; ficam fixadas aqui, antes de qualquer número prospectivo:

- `config/shadow.toml`: `name = "sol_per_nwp"`, `scope = "ne"`, `techs = ["sol"]`, **`start = "2026-10-26"`**, `status = "active"`, `primary = "crps"`, **`family = true`** (a regra da H91; a alternativa `family = false` está pronta num commit à parte, abaixo), sem `versus` (a incumbente é a produção, contra a qual o item 6 foi checado).
- **Regra do `start`.** O `start` é o dia seguinte ao merge do commit que declara. Está escrito 2026-10-26 (merge em 2026-10-25); **se o merge for depois de 25/10, o `start` passa para o dia seguinte ao merge**, por commit, antes do primeiro dia.
- **Célula:** a variante contra a **produção**, CRPS completo de 99 níveis nas horas de sol (`clearsky_ghi` > 0, como as outras células solares), DM-HLN sobre a perda diária, n ≥ 90 dias de emissão prospectivos (`config/eval_protocol.toml`, `[promotion]`); com `family = true`, p-valor de Holm com m = 12.
- **Receita ao vivo, a do braço C:** o quadro de emissão da própria produção (GFS + IFS + ICON do snapshot: a sombra **não busca nada** que a produção já não busque; `SHADOW_NWP` = os NWPs de produção), o artefato `sol_per_nwp` (o P, com os três modelos de um NWP em `meta["bag_members"]`, cada um com a sua lista de features de `ne_per_nwp.split_features` e os seus boosters; `shadow.BagModel` serve a média com pesos 1/4, cada linha ordenada, a operação de `ne_per_nwp.combine`), o calibrador de produção (`CALIBRATOR["sol"]`) sobre a semente walk-forward do braço C (`sol_per_nwp_seed.parquet`) mais os logs próprios. Sem um NWP de produção no snapshot ou com buraco (o dia em que a produção cai para `sol_gfs`), não emite, nunca preenchida depois.
- **Refit mensal:** `scripts/train_shadow.py --variant sol_per_nwp`, quatro ajustes por mês (o `fit_month_model` de produção sobre a lista de P e sobre cada lista de um NWP, o que o walk-forward da H91 ajusta para o mês), **sem portão de promoção** (o portão carregaria o artefato ativo como um modelo só, o P, não a média servida); um refit ruim é apanhado por `assert_nwp_complete`, pela reemissão e pelo placar. Passo próprio no `.github/workflows/refit-monthly.yml` (`Refit shadow sol_per_nwp`, `continue-on-error`, descarte só de `*sol_per_nwp*`, alerta; nunca bloqueia a produção nem a `sol_points`).

### Conferências antes da declaração

Tudo offline (`NEML_NWP_OFFLINE=1`, toda conexão de rede recusada), `nice -n 15`.

1. **O artefato de outubro.** `sol_per_nwp`, sha256 `d203d5a6168a…`, mês 2026-10 (`trained_through` 2026-09-30 23:00), 2,4 MB comprimido, features P 60, Mg 30, Mi 30, Mc 30; treinado por `train_shadow.py --variant sol_per_nwp --month 2026-10-01` no quadro do refit (store do ONS, caches de NWP como estão), com o código do commit `262ad2d` (o `git_sha` do meta), 59,9 s de parede com a semente (carga média 7,0 / 5,8 / 5,4 no início, 10,5 / 7,2 / 5,9 no fim; máquina compartilhada). **Determinismo contra uma execução anterior:** um primeiro treino (código igual, ainda não commitado, sha `c14b3a9c450b…`, descartado por não ter um `git_sha` verdadeiro) deu os mesmos boosters de P, os mesmos três membros e a mesma semente byte a byte; só `created_at` e `git_sha` mudam no meta.
2. **O P do artefato é o artefato de produção.** Nas 504 linhas de outubro do quadro do refit, o membro P prevê exatamente o que prevê `sol.json.gz` de produção (sha `6eeff6ab8b24`, mês 2026-10): |Δ| máx. **0,0**, mesma lista de 60 features.
3. **A semente é o braço C da H91.** A semente (walk-forward da média sobre o quadro do refit, dias de emissão 2024-10-01..2026-10-21, 17 862 linhas, cortada antes do `start`) bate com o `raw_ne_sol_C` gravado pela H91 em **todas** as linhas de 2024-10 a 2026-09 até 1,8e-12 MW (ordem de soma do BLAS). Em outubro de 2026 (264 linhas em comum) difere em até 96,5 MW, e o P do artefato difere do P da H91 nas mesmas linhas em até 77,2 MW: o quadro do refit (store do ONS) e o do estudo (raw do ONS) só diferem em outubro, nas features defasadas do realizado (`mean_24h`, `same_hour_d1`, `same_hour_d7`, `kt_d1`) e no `y` de 178 horas com alvo em 2026-10-01..10-12 (revisão do ONS); até 2026-09 os quadros são iguais (só o `y` de outubro difere). A mesma diferença que a `ne_ens_mos` e a `ne_points_reg_bag` registraram. Os dias 2026-10-22..25 não têm semente (o quadro termina em 10-21, o store em 10-22): o histórico do calibrador tem esse buraco de 4 dias até os logs próprios começarem.
4. **Testes** (`tests/scripts/test_shadow_per_nwp.py`, 17, cada um visto vermelho com um mutante): o registro e as tabelas (os NWPs de produção, nenhuma busca, nenhum ponto); a sombra não busca nada além do que a produção busca; os membros particionam as colunas NWP de P; a média é `ne_per_nwp.combine` dos quatro membros com pesos 1/4 (mutante: a média sem o Mc); cada membro é o ajuste do `walk_forward` da H91 para o mês, na ordem P, Mg, Mi, Mc (mutante: os membros fora de ordem); o artefato volta como os mesmos quatro membros; a semente é o walk-forward do braço C cortado antes do `start`, com o `start` no meio do mês (mutante: a semente com o dia do `start`); a emissão serve a média (não o P) ao lado da produção e da `sol_points`; o log é gravado uma vez (uma segunda emissão do dia, com outro relógio, acha o log e não o toca; mutante: gravação atômica no lugar da write-once); com a sombra funcionando, sem artefato ou com o artefato corrompido, a produção (inclusive o sha do snapshot) e os logs da `ne_bias`, da `ne_level` e da `sol_points` ficam bit a bit iguais aos de sem ela, e a quebrada só avisa (mutantes: a sombra pedindo os 18 pontos, o que muda o snapshot; a exceção escapando do `emit`); a reemissão é bit a bit (mutante: o artefato carregado pelo sha sem os membros), inclusive pelo sha no arquivo, com o artefato ativo apagado (mutante: a busca pelo sha sem o `archive/`); um controle vermelho que serve só o P reprova a reemissão (mutante: o veredito da reemissão sempre "exato"); o passo do refit. Os testes do placar passam de 19 a 20 células, com a família em 12 (`family = true`) ou em 11 (`family = false`).

### Custo declarado

Por refit mensal, quatro ajustes (o P ~1,0 s e cada modelo de um NWP ~0,5 s no Mac, contra um da `sol_points`), e um artefato de 2,4 MB comprimido gravado duas vezes no git a cada refit (o ativo e o arquivo), ~4,8 MB por mês no histórico. O P duplica o ajuste da produção (o mesmo modelo, treinado duas vezes); reusar o artefato de produção pouparia ~1 s por mês, mas ligaria a reemissão da sombra ao arquivo de produção, e não vale o acoplamento. `scripts/rollback_model.py` não trata nenhuma sombra hoje; a reemissão acha o artefato antigo pelo sha no arquivo, como as outras.

### A decisão do usuário: `family = true` ou `family = false`

O branch traz `family = true` (a regra da H91). O commit seguinte, num branch à parte (`h91b-sol-per-nwp-decl-descriptive`), troca só isto por `family = false` (descritiva, m continua 11), com a descrição, este parágrafo e os testes de contagem ajustados.

- **`family = true` (m = 12).** A favor: segue a regra registrada antes de qualquer número, sem desvio; a célula pode levar a uma promoção se vencer em n ≥ 90 dias; a H94 não derruba o ganho contra a produção, só a explicação. Contra: dilui o Holm das 11 células que já estão na família (o menor limiar passa de 0,05/11 = 0,00455 para 0,05/12 = 0,00417); se promovida, promove um efeito de conjunto que uma receita mais barata (subespaço aleatório, S, ou outra média) talvez reproduza; quatro modelos por mês a guardar e a reverter.
- **`family = false` (m = 11).** A favor: nenhuma diluição das células existentes; segue o precedente da `ne_ens_mos` (H90), posta fora da família pelo usuário depois que um controle (H97) mostrou que a explicação registrada não se sustentava. Contra: é um desvio da regra da H91, a registrar como decisão do usuário antes do primeiro dia; mesmo vencendo, a sombra não promove nada sem um registro novo; e o precedente não é o mesmo caso (na H97 o conjunto nada somava sobre outra sombra; aqui C ainda vence a produção, o que muda é só o porquê).
