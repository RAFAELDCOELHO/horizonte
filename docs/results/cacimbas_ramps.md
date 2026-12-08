# Cacimbas: a cobertura nas rampas e o −2,3 % contra o ONS (H59)

<!-- REGISTRO -->
Hipótese H59 do `docs/results/hypothesis_ledger.md` (a linha vai no relatório da tarefa; o ledger tem outro dono). Protocolo de medição: `config/eval_protocol.toml` v3 (sha256 `9431a5420fa3352e12d03b2a8202bd4417281d2b85fc6d649fce6f5b75ef896c`). O diagnóstico da Parte 2 está em `docs/results/cacimbas_vs_ons.md`.

**Congelamento.** O texto da seção "Pré-registro" (da linha `## Pré-registro` até antes de `## Resultado`) foi congelado em **2026-10-18 20:28:13 UTC**, antes de existir o código do calibrador V1 e antes de qualquer cobertura de V1 ou C; sha256 `8e82535f6a59e5ca3a87cee23d87c33735fa327a15c8429514adf2762467e981`. Conferir com `awk '/^## Pré-registro/{f=1} /^## Resultado/{f=0} f' docs/results/cacimbas_ramps.md | shasum -a 256` (o teste `tests/experiments/test_cacimbas_ramps.py` faz isso). **Desvio de processo** (o mesmo da H53 a H57): o ledger pede o commit do critério antes do resultado e esta tarefa não podia commitar; a evidência da ordem é o sha256 com a hora. O Tier 1 deve commitar o ledger, este doc, o script e o teste juntos. `HEAD` na hora do congelamento: `61081ea`.
<!-- /REGISTRO -->

## Pré-registro

### O que já era conhecido antes de escrever isto (e foi lido, não calculado, salvo os itens 4 e 5)

1. `probabilistic_eval.md` e `conformal_level.md`: cobertura do intervalo de 80 % entregue na Cacimbas, em 2025-01-01 a 2026-10-12, de 0,679 nas horas de rampa **realizada** (decil superior de |Δy em 3 h, `ramp_mask` sobre `y`) contra 0,817 nas demais.
2. H40 (`conformal_level.md`, variante (b)): um grupo Mondrian de rampa **prevista** (|q50(h) − q50(h−3)| no tercil superior da janela de cada hora, sobre a escala por nível) foi rejeitado; cobertura de rampa realizada 0,672 na Cacimbas. H51 (escala pela curva de potência) e H52 (deslocamento de fase) também foram rejeitadas, e a H52 mostrou que o ganho do deslocamento some quando a máscara de rampa é conhecida na emissão: a máscara por `y` realizado seleciona as horas em que o erro já aconteceu. **A expectativa honesta é que esta H59 seja rejeitada**; ela é registrada porque o enunciado pede o teste com a rampa prevista no calibrador da usina e com critério declarado.
3. Os dados são os do período de desenvolvimento, já visto por dezenas de estudos. O veredito é descritivo: o rótulo máximo é "candidata a sombra".
4. **Lido antes de registrar, e por isso fora do veredito**: o calibrador de produção (a base), rodado sobre as 15.438 linhas de desenvolvimento da Cacimbas, cobre 0,8035 no geral; 0,6785 nas horas de rampa realizada (n = 1.350); **0,8215 nas horas de rampa prevista** (decil superior de |q50(h) − q50(h−3)|, n = 1.350) e 0,8017 fora dela. Ou seja: na máscara conhecida na emissão a base já está dentro de 0,80 ± 0,05. O critério de rampa prevista pedido no enunciado, sozinho, seria cumprido por quem não fizesse nada; por isso o critério 4 abaixo exige ganho sobre a base na rampa realizada.

5. **Calculado antes de registrar a Parte 2, e por isso fora de qualquer veredito**: na exploração do `ons_compare`, o backtest de `ons_compare.py` pontua `b_mnwp.q0.5` (`multi_q50`) e não o `q0.5` da mistura de produção; nas mesmas linhas, sem corte, o skill contra o `val_previsao` é aproximadamente −0,022 com o `b_mnwp` (reproduz o −2,3 % do `ons_compare.md`) e aproximadamente +0,029 com o `q0.5` de `calib_seed_cacimbas.parquet`. A decomposição da Parte 2 é a análise completa disso; a regra de leitura abaixo foi escrita sabendo desse achado.

### Hipótese H59

Um calibrador Mondrian condicionado à rampa **prevista** (conhecida na emissão) corrige a cobertura do intervalo de 80 % nas horas de rampa da Cacimbas sem alargar a faixa média além de X e sem piorar o Winkler.

### Dados e medição

* Linhas: `conformal_level.load_rows` da Cacimbas (`calib_seed_cacimbas.parquet`: mediana de produção, isto é, 0,2 · LightGBM + 0,8 · média(AE, N-HiTS, TFT), cada membro com o viés de 14 dias, e q10/q90 brutos; `y` do ONS; capacidade 86,1 MW). Aquecimento de 2024-10-01 a 2024-12-31 (só alimenta os calibradores); pontuação nas emissões de 2025-01-01 a 2026-10-12.
* Todo calibrador roda dia a dia por `models.d1.conformalize`: o resíduo de um alvo só entra depois de `obs_cutoff` da emissão. Nenhuma chamada à Open-Meteo; só caches locais.
* Linhas pontuadas: `y` observado e intervalo finito em **todos** os calibradores abaixo (mesmas linhas para todos).

### Calibradores

* **base**: o de produção da usina, `MondrianMedian(60, miscoverage=0,2, gamma=0,005)` (`CALIBRATOR["eol"]`).
* **V1 (a variante registrada)**: `RampMondrian`, Mondrian por (hora, bloco de rampa prevista).
  * Δc de uma linha = |q50(h+1) − q50(h−1)| / capacidade, com os dois q50 da MESMA emissão (conhecidos na emissão; as horas 0 e 23 não têm Δc e ficam fora do bloco de rampa).
  * Limiar τ = quantil 0,80 de todos os Δc já armazenados (alvos observados na emissão, histórico inteiro, recalculado a cada emissão). Com menos de 240 Δc armazenados não há divisão. O bloco de rampa é Δc ≥ τ (cerca de 20 % das linhas); o resto é o bloco normal. As linhas já na janela são reclassificadas com o τ vigente.
  * Janela de 120 resíduos por hora (o dobro da produção, para que o bloco de rampa, cerca de 24 resíduos por hora, tenha ranks finitos). O offset de uma linha vem dos resíduos da janela da sua hora que estão no mesmo bloco; se o bloco tem menos de 10 resíduos, usa a janela inteira da hora. ACI por hora com `gamma = 0,005`, igual à produção.
* **C (controle, não conta no veredito)**: a base com janela de 120 resíduos por hora e sem bloco. Separa o efeito do bloco do efeito da janela maior.

Constantes fixadas agora, sem ajuste no teste: quantil 0,80 do limiar, mínimo 240 de Δc, janela 120, mínimo 10 por bloco, `gamma` 0,005, α = 0,2.

### Máscaras de rampa usadas na avaliação (todas sobre as linhas pontuadas)

* **rampa prevista**: decil superior de |q50(h) − q50(h−3)| da mesma emissão (convenção do pós-hoc da H52; `evaluation.probabilistic.ramp_mask` aplicada ao q50 em vez de `y`). É a "rampa prevista" do enunciado.
* **rampa realizada**: decil superior de |Δy em 3 h|, o `ramp_mask` do protocolo (`ramp_quantile = 0,9`, `ramp_horizon_hours = 3`). É a medida em que o defeito (0,679) apareceu.
* **bloco de V1**: Δc ≥ τ (descritivo).

### Critérios (todos sobre V1 contra a base; X = 3 %)

1. Cobertura nas horas de **rampa prevista** (decil) em 0,80 ± 0,05, isto é, em [0,75; 0,85].
2. Cobertura geral em 0,80 ± 0,03, isto é, em [0,77; 0,83].
3. Largura média do intervalo entregue (`conf_hi − conf_lo`, todas as linhas pontuadas) de V1 não passa de **1,03 ×** a da base (X = 3 %).
4. Não trivialidade: cobertura nas horas de **rampa realizada** de V1 ≥ cobertura da base + 0,03.
5. Winkler (α = 0,2) de V1 não pior que o da base: variação pontual ≤ 0 %.

Veredito (regra fixada agora):

* **candidata a sombra `plants_ramp`**: 1 a 5 cumpridos.
* **inconclusiva**: 1, 2 e 4 cumpridos, mas 3 ou 5 não.
* **rejeitada**: qualquer um entre 1, 2 e 4 não cumprido.

Família de Holm: m = 1 (V1 contra a base, Winkler diário, DM-HLN com lag 6 e h = 1, como o protocolo). O controle C e todos os diagnósticos abaixo não entram na contagem. IC 95 % do Winkler: blocos móveis de 7 dias sobre a diferença diária, 2000 reamostragens, semente 0 (`conformal_level.block_ci`).

Se for "candidata", o resultado traz a descrição da sombra `plants_ramp` (calibrador, onde entra, o que mede), **sem implementá-la**.

### Diagnósticos descritivos (sem critério)

* Cobertura da base e de V1 e C: geral, por máscara de rampa, por ano (2025, 2026), por mês, e erros abaixo e acima do intervalo.
* **Placebo de seleção**: `y*` = clip(q50 + r_perm, 0, capacidade), em que `r_perm` embaralha os resíduos `y − q50` entre os dias dentro de cada hora (semente 0, só linhas pontuadas). Cobertura do intervalo da base sobre `y*`, no geral e nas horas de rampa de `y*` (decil superior de |Δy*| em 3 h). Se a cobertura de rampa de `y*` também cair bem abaixo da geral, a queda é efeito da máscara por valor realizado e não de um defeito do calibrador.
* Das horas de rampa realizada: parcela que é rampa prevista (decil) e cobertura da base em cada parte.

### Parte 2 (diagnóstico do −2,3 % sem corte; ver `cacimbas_vs_ons.md`)

Descritiva: não é comparação de veredito e não entra no ledger. Fixado agora, antes de rodar a decomposição:

* Modelos: **P** = a produção (`q0.5` de `calib_seed_cacimbas.parquet`, a mistura com viés) e **R** = o que o `ons_compare.py` chama de "nossa" no backtest (`operational_d1_preds_plant_cacimbas_b_mnwp.parquet`, o LightGBM multi-NWP anterior à receita). Referência: `val_previsao` do ONS. Linhas: o recorte do `ons_compare` (dias completos de 24 h com todos os métodos, 2025-01-01 a 2026-10-13); "sem corte" = corte conhecido e ≤ 1 % da capacidade; "com corte" = corte > 1 %.
* Decomposição do skill (1 − RMSE do modelo / RMSE do ONS, IC 95 % por blocos de dias de `models.d1.block_bootstrap_skill`) e do viés (média de modelo − `y`) por: corte (com, sem), nível de vento (tercis da média dos três NWP de vento a 100 m no sítio, conhecidos na emissão), hora do dia (4 blocos de 6 h), mês, e o cruzamento corte × vento.
* Pergunta "o modelo aprende o realizado cortado e prevê baixo sem corte?": **sim** se, nas horas sem corte, o viés de P (ou R) é negativo com IC 95 % abaixo de 0 **e** (viés² do modelo − viés² do ONS) responde por ≥ 50 % da diferença de MSE entre o modelo e o ONS (decomposição MSE = viés² + variância); **não** se o viés não é negativo ou explica menos de 50 %; **moot** se o modelo já ganha do ONS sem corte.
* Se for o corte: quantificar o que uma previsão de geração POTENCIAL mudaria com os caches já existentes da H16 (`curtailment_tournament_cacimbas_a` contra `curtailment_tournament_cacimbas_pot`, LightGBM multi-NWP com o alvo realizado contra o alvo "realizado + corte"): RMSE e viés sem corte contra `y`, skill contra o ONS sem corte, e RMSE contra o potencial (`y + corte`, limitado à capacidade) em todas as horas contra o do `val_previsao` (que é geração potencial). Sem treinar nada novo; não repete (b) e (c) da H16, só lê o que elas gravaram.
* Fora do escopo: editar `ons_compare.py`, qualquer produção, o ledger.
## Resultado

<!-- GERADO:INICIO -->
Gerado por `scripts/experiments/cacimbas_ramps.py` em 2026-10-18. Período de desenvolvimento (2025-01-01 a 2026-10-12), **já visto**: descritivo, não promove. 15.438 linhas em 647 dias, as mesmas para os três calibradores. IC 95 %: blocos móveis de 7 dias.

### Veredito contra o pré-registro: **rejeitada**

| critério | valor | cumprido |
|---|---|---|
| 1. cobertura em rampa prevista em [0,75; 0,85] | V1 0.827 [0.802; 0.850] (base 0.821) | sim |
| 2. cobertura geral em [0,77; 0,83] | V1 0.803 [0.785; 0.818] (base 0.803) | sim |
| 3. largura de V1 ≤ 1,03 × base (X = 3 %) | V1 43.73 MW contra 43.96 MW (-0.53 %) | sim |
| 4. cobertura em rampa realizada ≥ base + 0,03 | V1 0.679 [0.640; 0.715] contra base 0.679 [0.644; 0.714]: ganho +0.000 | não |
| 5. Winkler de V1 ≤ base (pontual) | +0.57 % [-0.27; +1.45], p DM-HLN 0.2062 (m = 1) | não |

### Cobertura do intervalo de 80 % por máscara

| máscara | linhas | base | C (janela 120, sem bloco) | V1 (bloco de rampa prevista) |
|---|---|---|---|---|
| todas | 15438 | 0.803 [0.788; 0.818] | 0.804 [0.785; 0.819] | 0.803 [0.785; 0.818] |
| rampa prevista (decil) | 1350 | 0.821 [0.797; 0.844] | 0.826 [0.797; 0.850] | 0.827 [0.802; 0.850] |
| rampa realizada (protocolo) | 1350 | 0.679 [0.644; 0.714] | 0.673 [0.633; 0.712] | 0.679 [0.640; 0.715] |
| fora da rampa prevista | 14088 | 0.802 [0.785; 0.817] | 0.801 [0.783; 0.818] | 0.801 [0.783; 0.817] |
| fora da rampa realizada | 14088 | 0.815 [0.800; 0.830] | 0.816 [0.799; 0.832] | 0.815 [0.798; 0.830] |
| bloco de rampa de V1 (Δc ≥ τ final, descritivo) | 2829 | 0.790 [0.767; 0.811] | 0.789 [0.767; 0.810] | 0.800 [0.779; 0.822] |
| 2025 | | 0.800 [0.781; 0.819] | 0.803 [0.780; 0.825] | 0.806 [0.784; 0.829] |
| 2026 | | 0.808 [0.785; 0.832] | 0.805 [0.778; 0.828] | 0.800 [0.774; 0.821] |
| rampa prevista 2025 | | 0.816 [0.778; 0.844] | 0.823 [0.781; 0.854] | 0.842 [0.806; 0.869] |
| rampa prevista 2026 | | 0.830 [0.793; 0.870] | 0.830 [0.783; 0.870] | 0.803 [0.767; 0.837] |

### Largura, erros por cauda e Winkler

| calibrador | largura média (MW) | abaixo do intervalo | acima do intervalo | Winkler (α = 0,2) contra a base, % [IC 95 %] | p DM-HLN |
|---|---|---|---|---|---|
| base | 43.96 | 0.099 | 0.097 | 59.09 MW (referência) | |
| C (controle) | 43.45 | 0.100 | 0.097 | -0.05 [-0.95; +0.83] | 0.9150 |
| V1 | 43.73 | 0.101 | 0.096 | +0.57 [-0.27; +1.45] | 0.2062 |

### Placebo de seleção (descritivo)

`y*` = q50 + resíduos embaralhados entre os dias dentro de cada hora; o intervalo é o da base, sem mudança. Se a cobertura de rampa de `y*` também cai, a máscara por valor realizado é a causa e o calibrador não tem um defeito de rampa.

| série | geral | horas de rampa (decil de \|Δ\| em 3 h da própria série) | fora da rampa |
|---|---|---|---|
| `y` real | 0.803 | 0.679 | |
| `y*` placebo | 0.823 | 0.632 | 0.841 |

### Horas de rampa realizada: quanto é rampa prevista (cobertura da base)

| parte | linhas | cobertura da base |
|---|---|---|
| realizada e prevista | 396 | 0.843 |
| realizada e não prevista | 954 | 0.610 |
| prevista e não realizada | 954 | 0.812 |
| nenhuma | 13134 | 0.816 |

### Cobertura por mês do alvo (base / C / V1)

| mês | base | C | V1 |
|---|---|---|---|
| 2025-01 | 0.686 | 0.671 | 0.668 |
| 2025-02 | 0.756 | 0.699 | 0.704 |
| 2025-03 | 0.867 | 0.860 | 0.856 |
| 2025-04 | 0.858 | 0.853 | 0.858 |
| 2025-05 | 0.797 | 0.837 | 0.832 |
| 2025-06 | 0.810 | 0.815 | 0.814 |
| 2025-07 | 0.782 | 0.785 | 0.806 |
| 2025-08 | 0.792 | 0.786 | 0.804 |
| 2025-09 | 0.858 | 0.857 | 0.863 |
| 2025-10 | 0.797 | 0.817 | 0.816 |
| 2025-11 | 0.807 | 0.835 | 0.833 |
| 2025-12 | 0.784 | 0.805 | 0.805 |
| 2026-01 | 0.733 | 0.728 | 0.718 |
| 2026-02 | 0.787 | 0.746 | 0.744 |
| 2026-03 | 0.895 | 0.880 | 0.874 |
| 2026-04 | 0.776 | 0.812 | 0.792 |
| 2026-05 | 0.750 | 0.781 | 0.785 |
| 2026-06 | 0.778 | 0.753 | 0.754 |
| 2026-07 | 0.835 | 0.788 | 0.802 |
| 2026-08 | 0.859 | 0.851 | 0.831 |
| 2026-09 | 0.843 | 0.868 | 0.851 |
| 2026-10 | 0.830 | 0.888 | 0.891 |

<!-- GERADO:FIM -->

## Leitura

**Veredito: rejeitada** (critérios 4 e 5 não cumpridos; o pré-registro previa isso, ver o item 2 do pré-registro). Nada vai para a sombra `plants_ramp`; por regra, a descrição da sombra só sairia se o veredito fosse "candidata".

* **O calibrador por rampa prevista não muda a cobertura da rampa que falha.** V1 cobre 0,679 [0,640; 0,715] nas horas de rampa realizada, o mesmo 0,679 da base; o ganho exigido era +0,03. Na rampa prevista (decil) a base já cobria 0,821 e V1 cobre 0,827 (o controle C, só a janela de 120, 0,826): o critério 1 passa, mas passa sem V1. Winkler +0,57 % [−0,27; +1,45] (p 0,21), largura −0,5 %; o controle C dá −0,05 %.
* **O defeito de 0,68 é, em boa parte, efeito da máscara.** A máscara por `y` realizado seleciona as horas em que o valor já saltou, e saltos grandes coincidem com resíduos grandes. O placebo (resíduos embaralhados entre os dias, intervalo da base inalterado) dá cobertura de rampa de `y*` de 0,632, abaixo até do 0,679 real, contra 0,823 no geral: um previsor com resíduos trocados ao acaso teria, nessa máscara, uma cobertura ainda pior que a da base. Não se mede defeito de calibrador com uma máscara que usa o desfecho.
* **A parte que falha não é conhecida na emissão.** Das 1.350 horas de rampa realizada, 396 (29 %) são também rampa prevista, e a base as cobre a 0,843; as outras 954 (71 %) não são rampa prevista e são cobertas a 0,610. É nelas que o intervalo falha, e nada do que o previsor sabe às 13 h as distingue das demais (erro de tempo ou de magnitude que a previsão não antecipa: H40 (b), H51, H52 dizem o mesmo por três caminhos). Mondrian por rampa prevista só poderia corrigir o que é previsto.
* **Leitura operacional.** Sobre a rampa conhecida na emissão, a cobertura entregue é 0,82 (IC 0,797; 0,844), dentro de 0,80 ± 0,05. O 0,68 deve ser lido como "cobertura condicionada a um evento já ocorrido", não como cobertura em horas que o cliente saiba de antemão que serão rampa. É a mesma conclusão que a H52 já registrara para a máscara de fase.
* **Por ano** a rampa prevista de V1 dá 0,842 (2025) e 0,803 (2026), a da base 0,816 e 0,830: diferenças dentro do ruído (IC de ±0,04), sem padrão.
* **Limites.** Desenvolvimento, já visto (a base foi lida antes do registro, item 4); uma só parametrização de V1 (quantil 0,80, janela 120), sem varredura, como registrado; o CRPS completo alinhado de V1 não foi calculado (só o Winkler), porque o critério 5 já a rejeita; a H40 (b) já tinha testado outra forma do mesmo grupo (tercil por hora, sobre a escala por nível) e foi rejeitada (Cacimbas: rampa realizada 0,672, Winkler +0,86 %).

## Linha do ledger (H59, proposta; o ledger não foi editado)

Para o dono do ledger colar depois da H57 (totais: +1 comparação de veredito, +1 em estudo pré-registrado):

```
| H59 | 2026-10-18 | `cacimbas_ramps.md` | Um calibrador Mondrian por (hora, bloco de rampa PREVISTA na emissão: Δc = \|q50(h+1) − q50(h−1)\| / capacidade no quintil superior, limiar fixado nos alvos já observados, janela 120) leva a cobertura do intervalo de 80 % nas horas de rampa prevista a 0,80 ± 0,05 e a geral a 0,80 ± 0,03, com largura média ≤ +3 % (X) e Winkler pontual ≤ base, e ainda ganha ≥ +0,03 de cobertura na rampa realizada sobre a base (a base já cobria 0,821 na rampa prevista, visto antes do registro); o controle C (só a janela) não conta. Parte 2, descritiva e fora da contagem: decomposição do −2,3 % sem corte contra o `val_previsao` (`cacimbas_vs_ons.md`) | caci | 1 (V1 contra a base, Winkler; Holm m = 1) | 0 | s (sha256 do texto `8e82535f6a59…2467e981`, 2026-10-18 20:28:13 UTC, antes do código de V1 e de qualquer cobertura de V1; commit pendente: sem commit na tarefa) | rejeitada: cobertura na rampa prevista 0,827 (base 0,821) e geral 0,803, largura −0,5 %, mas na rampa realizada 0,679 (base 0,679, ganho +0,000 < +0,03) e Winkler +0,57 % [−0,27; +1,45]. Placebo: com resíduos embaralhados a cobertura de rampa de `y*` é 0,632, então o 0,68 é efeito da máscara por valor realizado; 71 % das horas de rampa realizada não são rampa prevista (cobertura 0,610). Parte 2: o −2,3 % é do `b_mnwp` que o `ons_compare.py` pontua e não da produção (+2,9 % [+0,4; +5,2] sem corte); no `b_mnwp` o alvo realizado explica (alvo potencial: viés −2,99 para −0,21 MW, RMSE +5,1 %), ao custo de −35 % nas horas com corte | nada (corrigir a métrica do `ons_compare.py` é decisão do Tier 1) |
```

## Reprodução

```
PYTHONPATH=src:scripts:scripts/experiments .venv/bin/python scripts/experiments/cacimbas_ramps.py --part 1    # reescreve só o bloco gerado
PYTHONPATH=src:scripts:scripts/experiments .venv/bin/python scripts/experiments/cacimbas_ramps.py --part 2    # cacimbas_vs_ons.md
.venv/bin/python -m pytest -q --no-cov tests/experiments/test_cacimbas_ramps.py
awk '/^## Pré-registro/{f=1} /^## Resultado/{f=0} f' docs/results/cacimbas_ramps.md | shasum -a 256   # deve dar o sha256 do Registro
```

O script recusa rodar se o texto congelado do pré-registro mudou. Só lê caches locais (`data/processed/`, `data/operational/`); não chama a Open-Meteo. A Parte 1 leva cerca de 10 s.

Script `scripts/experiments/cacimbas_ramps.py` (sha256 `910f4e707259121cf5643a52beda2af072d6f3971a29db41d918915aed0f32fe`), teste `tests/experiments/test_cacimbas_ramps.py` (15 testes; sha256 `3c8994e7f4b51853f8c85ee9dac1771eb92d61a6f0d1885428ef2eee0e23f2ed`). Todos os números acima e os de `cacimbas_vs_ons.md` foram regerados por essa versão do script; duas execuções seguidas dão arquivos idênticos (sementes fixas). A primeira execução da Parte 1 usou uma versão anterior do script (só diferiam o formato do cabeçalho e a ordem de uma tabela da Parte 2); os números da Parte 1 não mudaram.
