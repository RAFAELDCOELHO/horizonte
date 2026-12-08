# O conjunto das eólicas das usinas na eólica do NE (H56)

## Pré-registro

Escrito e congelado em 2026-10-18 **antes** de qualquer número de acurácia dos braços B e E (o único dado visto antes foi o tempo de ajuste de um mês, ver "Custo"). Tudo abaixo vale como evidência de **desenvolvimento**: o período 2025-01..2026-10-12 já foi visto por vários estudos (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; o arquivo tinha sha256 `9431a5420fa3352e12d03b2a8202bd4417281d2b85fc6d649fce6f5b75ef896c` na hora do congelamento). A promoção só vem do placar prospectivo da sombra (n >= 90 dias de emissão), nunca deste teste. Hipótese H56 do `docs/results/hypothesis_ledger.md`.

### O que já se sabia (e por que é uma pergunta nova)

As usinas eólicas (Cacimbas, Malhadinha) emitem `0,2 x LightGBM + 0,8 x média(Analog Ensemble, N-HiTS, TFT)`, cada membro com a correção de viés recente da receita das usinas (`src/models/d1_ensemble.py`, `scripts/plants_d1.py`; H25, `sota_tournament_a.md`: ganho de RMSE de 2,2 % e 3,1 % contra o LightGBM com viés, só nessas duas usinas). A eólica do NE agregado (`scripts/operational_d1.py`, série `eol`) emite só o LightGBM quantílico (GFS + IFS + ICON, parâmetros padrão, sem correção de viés) com o conformal `mondrian_median_aci`. O ledger (H01 a H55) e os docs de resultados não têm nenhum teste do conjunto no NE agregado; o torneio A só rodou em `caci` e `malh`. A variante `ne_bias` da sombra testa o viés no NE, mas sem o conjunto, e não tem teste de desenvolvimento no NE (nota do ledger).

### Hipótese

Aplicar ao NE a receita do conjunto das usinas, sem retunar nada, reduz o RMSE do q50 do D+1 da eólica do NE em pelo menos 1,5 % contra a produção, e o ganho não vem só da correção de viés. H0: o conjunto não traz informação além do LightGBM de produção (com ou sem viés).

### Série e janela

Só `ne_eol` (eólica do NE, ONS, alvo D+1 00 a 23 h, emissão em D às 13:00 BRT, observações até D-1 23:00, UTC-3). Solar não entra (o conjunto é de vento). Treino a partir de **2024-03-01** (`NWP_TRAIN_START`), aquecimento do conformal a partir de 2024-10-01 (não pontuado), **pontuado nos dias de emissão de 2025-01-01 até o último com alvo observado** (2026-10-11 com o cache atual; `holdout.development` termina em 2026-10-12). Refit mensal: o modelo de um mês usa só alvos <= D-1 23:00 do primeiro dia de emissão do mês (`obs_cutoff`).

### Receita (sem retunar; nada é ajustado no período de avaliação)

- **Membros:** `models.d1_ensemble.CONFIGS` como estão (Analog Ensemble com pesos [0,849; 1,686; 0,465] por NWP, k = 150, janela de hora 2; N-HiTS e TFT com as configurações do torneio A, 3 sementes), ajustados por `de.fit_predict_month`, a função do refit mensal e da emissão diária das usinas, por `plants_d1.ensemble_walk_forward`. Nada de busca de hiperparâmetros.
- **Mistura:** `de.BLEND_W = 0,8`, `de.mix_rows`, por `plants_d1.mix_with_members`: cada membro e o LightGBM com a própria correção de viés (`models.d1.WIND_BIAS`: por hora, 14 dias, beta 0,5), linha a linha com os membros que existem (sem nenhum membro, a linha fica com o LightGBM).
- **LightGBM de dentro da mistura:** o de produção do NE (parâmetros padrão, GFS + IFS + ICON, 60 features), lido do cache do walk-forward de produção (`eol_b_mnwp`). **Não** se usam `WIND_PARAMS` nem parada antecipada nele (a receita regularizada das usinas nunca foi validada no NE, e trocá-la mudaria duas coisas ao mesmo tempo).
- **Teto das correções e dos membros:** a capacidade eólica instalada do NE do último dia do snapshot ANEEL SIGA em `data/operational/aneel_siga_ne.parquet` (cota de folga; o pico observado é cerca de 23 GW).
- **Pseudo-sítio:** os membros leem 15 colunas por "usina" (5 variáveis de NWP x GFS, IFS, ICON, em `d1_ensemble.nn_cov_cols`) mais o calendário. No NE essas colunas são a **média simples dos 3 sítios de produção** (Fortaleza, Mossoró, Caetité) de cada coluna, chamada `<coluna>_ne_eol`; um sítio com buraco torna a média NaN (nada é preenchido). É a única adaptação do código das usinas e é uma **limitação declarada**: o LightGBM vê os 3 sítios separados, os membros veem a média. Pesos por capacidade e outras escolhas de agregação ficam fora do escopo.
- **Linhas:** as do braço P (o quadro multi-NWP depois de `drop_nwp_gaps`), as mesmas nos três braços; a mesma lista de features de produção filtra as linhas de treino dos membros. Linhas que um membro não consegue servir (entrada faltando, buraco na geração passada) ficam com os membros restantes ou com o LightGBM.
- **Calibração:** `CALIBRATOR["eol"]` (`mondrian_median_aci`), igual nos braços, por `evaluation.probabilistic.dense_walk_forward` (também a grade de CRPS completo).

### Braços

- **P (produção):** o LightGBM do NE, sem correção, como emite hoje.
- **B (controle do viés):** P com a correção de viés das usinas. Responde se o ganho vem só do viés (já em estudo na sombra `ne_bias`).
- **E (o conjunto, braço primário):** `0,2 x B + 0,8 x média(AE, N-HiTS, TFT)`, cada membro com a própria correção.
- **Descritivos (fora do veredito, sem Holm):** E2 (E sem o TFT) e o RMSE do q50 de cada membro com viés, nas mesmas linhas pontuadas. Não há placebo: não há features novas; o controle de "efeito de somar coisas" aqui é B.

### Métricas

- **Primária:** RMSE do q50 (MW), todas as horas dos dias pontuados. Ganho = 1 - RMSE(braço)/RMSE(referência). IC 95 % por `models.d1.block_bootstrap_skill` (bloco móvel de **7 dias**, 1000 sorteios, semente 0). Valor-p unilateral (H1: o braço é melhor) = fração de 10 000 sorteios do mesmo bloco de 7 dias com ganho <= 0, com +1 no numerador e no denominador (`aifs_d1.gain_draws`, `one_sided_p`).
- **Secundárias, com papel de condição:** CRPS **completo** (grade de 99 níveis alinhada ao intervalo entregue, `crps_dense_per_obs`) de E contra P, com IC de bloco de 7 dias; cobertura do intervalo calibrado de 80 % de E; ganho de RMSE de E contra P por ano (2025 e 2026 isolados).
- **Descritivas:** CRPS de 3 pontos, largura, cobertura bruta, B contra P, E2, membros.
- **Holm:** família deste estudo com **m = 2**: os valores-p unilaterais de E contra P e de E contra B no RMSE do q50 da `ne_eol` (`aifs_d1.holm`). Não é a família de promoção do placar (esse estudo está no desenvolvimento e nunca promove).

### Critério de aceitação (fixado aqui, aplicado mecanicamente)

O estudo é **aprovado** se, ao mesmo tempo:

1. o ganho pontual de RMSE do q50 de E contra P é **>= 1,5 %** (o limiar da família dos estudos da eólica do NE, H50);
2. o IC 95 % do ganho de E contra P **exclui 0** e o valor-p com Holm (m = 2) é **<= 0,025**;
3. o ganho de E contra B tem IC 95 % que **exclui 0** e valor-p com Holm (m = 2) **<= 0,025** (o conjunto traz algo além do viés);
4. o **CRPS completo** de E não é pior que o de P: ganho pontual >= 0;
5. a **cobertura** do intervalo calibrado de 80 % de E fica em **0,80 +- 0,03** (0,77 a 0,83);
6. o ganho pontual de RMSE de E contra P é **> 0 em 2025 e em 2026**, cada ano isolado (o IC de cada ano é reportado como ressalva, sem mudar o rótulo).

Rótulos: aprovado → **candidato a sombra prospectiva** (uma variante `ne_ensemble` precisaria de artefatos de membros do NE e de pré-registro próprio; nada vira produção por este estudo). Não aprovado e limite superior do IC do ganho de E contra P < 1,5 % → **rejeitado**. O resto → **inconclusivo**. Nos dois casos não aprovados, não se cria variante.

### Custo de CPU (medido antes de qualquer acurácia)

Um mês de ajuste (2025-06, 10 817 linhas de treino, 720 de teste, uma thread por processo, neste Mac de 12 núcleos, sem pontuar nada): Analog Ensemble 0,1 s, N-HiTS 10,9 s, TFT 119,4 s, cerca de 130 s no total. Os 25 meses de aquecimento mais teste (2024-10 a 2026-10) somam cerca de 55 a 65 min de CPU em uma thread; com 8 processos o tempo de relógio projetado é de 8 a 12 min, abaixo do limite de 60 min. **O braço E tem os três membros.** Regra de redução, fixada agora e não depois do resultado: se o tempo de relógio medido com 8 processos passar de 60 min, E passa a ser a mistura sem TFT (a definição de E2), o fato entra em "Desvios" e o TFT sai do veredito. O custo medido (relógio e CPU dos processos filhos) vai para "Resultado".

### Determinismo

Todas as sementes são as do código das usinas (probe 0 e sementes 1 a 3 das redes, uma thread do torch por processo, LightGBM de produção do cache, bootstrap com semente 0, sorteios do valor-p com a semente do `aifs_d1`). Depois da execução, um mês é ajustado de novo e comparado bit a bit com o cache; o resultado é reportado em "Resultado".

### Dados e cota

**Nenhuma chamada à API.** Só caches locais: previous-runs de GFS, IFS e ICON dos 3 sítios em `data/raw/open_meteo/` (leitura por `multi_nwp_extend.read_cache`, sem recarregar), geração do ONS em `data/raw/ons/ne_eol`, `data/operational/oni.parquet`, `data/operational/aneel_siga_ne.parquet` e o walk-forward de produção em `data/processed/operational_d1_preds_eol_b_mnwp.parquet` (válido para as mesmas features e o mesmo último dia, conferido por `cached_walk_forward`). Faltando dado, o script falha; nada é preenchido.

### Fora do escopo

Retunar membros, pesos da mistura, k do Analog Ensemble ou o viés; pesos por capacidade ou outra agregação dos sítios; o conjunto com os índices regionais (H50) ou com o AIFS; `WIND_PARAMS` no LightGBM do NE; solar; qualquer mudança em `src/`, `scripts/` fora de `scripts/experiments/`, `config/`, workflows ou `web/`. Execução única: um erro de código corrigido e re-executado fica registrado em "Desvios"; nada do que está acima muda depois de ver o resultado.

### Como rodar

```
PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/ne_wind_ensemble.py --workers 8
```

O congelamento é a extração `awk '/^## Pré-registro/{f=1} /^## Resultado/{f=0} f' docs/results/ne_wind_ensemble.md | shasum -a 256` (da linha "## Pré-registro" até antes de "## Resultado").

## Resultado

Executado em 2026-10-18 por `scripts/experiments/ne_wind_ensemble.py` (`--workers 8`). Ordem (horário de Brasília):

| passo | quando | o quê |
|---|---|---|
| pré-registro | 16:04:47 (19:04:47 UTC) | texto da seção "Pré-registro" congelado, da linha `## Pré-registro` até antes de `## Resultado`; sha256 `4c842dba2a71091acfaddddc26ef1f5accc643ea120829531b9a993784432b12` |
| ledger | logo depois | linha H56 acrescentada (`pré = s`, o sha256 acima, veredito pendente); o ledger tinha sha256 `199127cf9c0c0fb6db71c16b25bfce0ea1ddc5f4cc96bff004736aebeba7fde0` depois da linha |
| execução | 16:05:04 a 16:21 | primeiro log do ajuste dos membros 17 s depois do congelamento; um passe, sem re-execução |
| determinismo | depois | o mês 2025-06 ajustado de novo (AE, N-HiTS, TFT) é idêntico bit a bit ao cache, diferença máxima 0,0 |

**Desvio de processo**, o mesmo da H53 e da H55: o ledger pede o commit do critério antes do resultado; esta tarefa não podia commitar. A evidência da ordem é o sha256 do texto e a hora acima. O Tier 1 deve commitar o ledger, este doc, o script e o teste juntos. Nenhum texto da seção "Pré-registro" mudou depois do congelamento (reconferir com o `awk` de "Como rodar").

### Tabela

646 dias de emissão (2025-01-01 a 2026-10-11), 15 414 horas; 60 features de produção; teto de capacidade 32 604,7 MW. O braço P reproduz exatamente o P do `ne_nwp_points.md` (RMSE 2106,875 MW, CRPS completo 1121,704 MW). Membros servem 99,3 % das linhas de 2025 em diante; o resto fica com o LightGBM.

| braço | RMSE q50 (MW) | ganho de RMSE vs P (IC 95 %) | CRPS completo (MW) | ganho do CRPS completo vs P (IC 95 %) | cobertura 80 % (bruta) | largura (MW) |
|---|---|---|---|---|---|---|
| P, produção (LightGBM, GFS+IFS+ICON) | 2106,875 | — | 1121,704 | — | 0,803 (0,613) | 5032,3 |
| B, P com correção de viés (14 d, beta 0,5) | 1968,210 | +6,58 % (+4,69; +8,61) | 1082,564 | +3,49 % (+2,06; +5,15) | 0,804 (0,650) | 4966,5 |
| **E**, 0,2 B + 0,8 média(AE, N-HiTS, TFT) | **1916,149** | **+9,05 %** (+6,46; +11,68) | 1048,258 | +6,55 % (+4,29; +8,80) | 0,801 (0,851) | 4821,6 |
| E2, sem o TFT (descritivo) | 1950,882 | +7,40 % (+4,63; +10,16) | 1064,578 | +5,09 % (+2,98; +7,43) | 0,800 (0,839) | 4896,7 |

| comparação | ganho de RMSE (IC 95 %) | p unilateral | CRPS completo (IC 95 %) | por ano |
|---|---|---|---|---|
| E contra P | +9,05 % (+6,46; +11,68) | 0,0001 | +6,55 % (+4,29; +8,80) | 2025: +7,95 % (+4,33; +11,37); 2026: +10,68 % (+6,77; +14,44) |
| **E contra B** | **+2,65 %** (+0,04; +4,91) | **0,0253** | +3,17 % (+1,18; +5,02) | 2025: +1,39 % (−2,19; +5,06); 2026: +4,48 % (+1,90; +7,32) |
| B contra P (descritivo) | +6,58 % (+4,69; +8,61) | — | +3,49 % (+2,06; +5,15) | 2025: +6,65 %; 2026: +6,48 % |
| E2 contra B (descritivo) | +0,88 % (−1,90; +3,38) | — | +1,66 % (−0,38; +3,72) | 2025: −0,56 %; 2026: +2,99 % |

Holm (m = 2): E contra P 0,0002; E contra B 0,0253. RMSE do q50 de cada membro com viés (15 312 linhas que todos servem; B tem 1968,2 MW no conjunto inteiro): AE 2259,2, N-HiTS 2025,4, TFT 2021,4 MW, cada um pior que B e a média melhor que B, como nas usinas. CRPS de 3 pontos: E contra P +11,6 %, E contra B +4,6 %.

### Custo de CPU

16,0 min de relógio com 8 processos e 73,4 min de CPU somados dos filhos (25 meses; o TFT é quase todo o custo). O relógio ficou abaixo do limite de 60 min do pré-registro, então **a regra de redução não disparou** e E manteve os três membros. A projeção do pré-registro (55 a 65 min de CPU, 8 a 12 min de relógio) saiu baixa (a causa não foi investigada; os meses finais têm mais linhas de treino do que o mês medido). Para a produção, o refit mensal do NE seria da ordem de 2 a 3 min de CPU de uma thread para os três membros (o mês de 2025-06 levou 130 s).

### Veredito: inconclusivo (regra aplicada mecanicamente)

| critério | resultado | passou |
|---|---|---|
| 1. ganho de RMSE de E contra P >= 1,5 % | +9,05 % | sim |
| 2. IC exclui 0 e Holm (m = 2) <= 0,025, E contra P | IC (+6,46; +11,68), Holm 0,0002 | sim |
| 3. IC exclui 0 e Holm (m = 2) <= 0,025, E contra B | IC (+0,04; +4,91), Holm 0,0253 | **não** (por 0,0003) |
| 4. CRPS completo de E não pior que o de P | +6,55 % | sim |
| 5. cobertura de E em 0,77 a 0,83 | 0,801 | sim |
| 6. ganho de E contra P > 0 em 2025 e em 2026 | +7,95 % e +10,68 % | sim |

O rótulo é **inconclusivo**, não "rejeitado" (o limite superior do IC de E contra P é +11,68 %, bem acima de 1,5 %) e não "candidato a sombra": o critério 3 falha por pouco e o limite inferior do IC é +0,04 %. Nada vira sombra por este estudo.

Leitura, sem mudar o veredito:

- Contra a **produção**, o conjunto ganha muito (+9,05 %, CRPS completo +6,55 %, cobertura 0,801, os dois anos), mas a maior parte vem da **correção de viés** sozinha (B: +6,58 %). Descontado o viés, o que o conjunto soma é +2,65 % (IC com o 0 na borda; 2025 isolado +1,39 % com IC incluindo 0, 2026 +4,48 % com IC > 0). No CRPS completo o conjunto soma +3,17 % sobre B (IC > 0).
- O TFT carrega o ganho sobre B: sem ele (E2) o ganho sobre B cai para +0,88 % (IC inclui 0). Descritivo; o E2 não estava na família de Holm.
- Nas usinas o ganho do conjunto sobre o LightGBM com viés foi de 2,2 % e 3,1 % (H25); no NE agregado é +2,65 %, da mesma ordem, mas com IC que mal exclui 0.
- Limitações: pseudo-sítio por média simples dos 3 sítios (os membros veem menos que o LightGBM), pesos e hiperparâmetros das usinas sem retunar, LightGBM de dentro da mistura com os parâmetros padrão do NE, e período de desenvolvimento já visto. A frente aberta pelo mesmo estudo é a correção de viés no NE (B, +6,58 %), que já está na sombra `ne_bias` desde 2026-10-17.

### Desvios

Nenhum desvio do pré-registro. Em tempo de execução o `numpy` emitiu 12 `RuntimeWarning` (`All-NaN slice` em `Timeline.windows`, código das usinas, inalterado) em janelas candidatas sem escala; nenhuma linha de saída do braço P ou dos membros ficou fora do esperado (membros servem 99,3 %).

### Custo de reprodução e arquivos

- Comando: `PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/ne_wind_ensemble.py --workers 8` (os meses dos membros ficam em `data/processed/operational_d1_preds_plant_ne_eol_ensemble.parquet`; sem `--recompute` a segunda execução leva segundos). Saídas: `data/processed/ne_wind_ensemble/report.md` e `results.json` (sha256 do JSON `bff2715caa8b036a85b912728b3aa8b6779cc0ec3586398ebb858cc00a0bca9b`).
- Script `scripts/experiments/ne_wind_ensemble.py` (sha256 `796a5cddef24e0612004bba9e3b5a0e747bc4ba093205ed6273fdb91e14400a8`), teste `tests/experiments/test_ne_wind_ensemble.py`. O script rodou com um sha256 diferente (`0f2b15e694a64b0b3986cec7ef68ad578d30207e39f4c73009066cd794a6a88a`); depois só mudaram o formato e o import de `numpy` não usado (`ruff`), e uma segunda execução, a partir do cache dos membros, reproduziu todos os números do JSON menos o custo (que no JSON guardado é o da primeira execução).
- Nenhuma chamada à API do Open-Meteo; só leituras de cache.
