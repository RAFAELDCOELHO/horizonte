# Viés sazonal da mediana da combinação M (C9 + `ne_points`) na eólica do NE: a correção por célula da H124 sobre M (H136, pré-registro, portão G136)

## Pré-registro

Escrito em 2026-11-06 e commitado **antes de qualquer número desta hipótese**. Até este commit não se calculou nenhuma previsão, erro, CRPS, viés ou cobertura dos braços novos (Mh, Mhp, abaixo), e o β e os cortes **não** foram escolhidos. O período é o de desenvolvimento, já visto por muitos estudos (`config/eval_protocol.toml`, `holdout.development`, `usable_for_promotion = false`). Nada muda em produção, nas sombras nem no protocolo. Se o portão passar, o que ele autoriza é pedir ao autor uma sombra.

### Origem, e o que já foi visto

- A H129 (`ne_c9_a_blend.md`, G129 vale) mostrou que M = 0,5 · C9 + 0,5 · A, nos quantis crus, erra menos que a `ne_points` (A) e que o C9 sozinhos. No descritivo acrescentado depois do resultado, sobrou um viés sazonal na mediana de M em 2026, por mês de emissão:
  - P(y ≤ q50) entre 0,59 e 0,64 de abril a agosto;
  - 0,42 em janeiro e 0,44 em fevereiro.
- O PIT de M rejeita a uniformidade por pouco (KS 0,049, p de bloco 0,032).
- **Já foi visto, declarado antes:** a mediana mês a mês de M, de A e do C9 em 2026 (H129), o resultado da H135 e o da H124.
- A H135 (`ne_c9_a_blend_season.md`, G135 não vale) tentou um peso do C9 por grupo de meses, com os grupos e os pesos aprendidos em 2025. Não ganhou de M em CRPS (−0,19 % [−1,96; +1,24]). A mediana mês a mês não se corrigiu onde estava enviesada, porque o padrão sazonal de 2025 não se repetiu nos mesmos meses de 2026. **Por isso esta hipótese não usa nenhum rótulo de mês nem de estação.** Ela usa uma correção que acompanha o viés recente, sem saber em que época do ano está.
- A H124 (`ne_points_bias.md`) mediu essa correção sobre A (o braço Ah, `shadow.hl_bias_correct`, as regras da H60). Em 2026, Ah teve CRPS 893,6 MW contra 943,6 MW de A, e P(y ≤ q50) 0,549 contra 0,641. **Nenhuma correção foi medida sobre M.**

### Pergunta

A correção por célula da H60/H124, aplicada sobre os quantis crus de M (Mh), com o β e os cortes escolhidos só em 2025, deixa a mediana de M mais perto de 0,5, no total e mês a mês, e erra menos que M em 2026?

### Braços (as linhas, o quadro e a entrega da H129)

- **A, C9:** os caches da H129 (`operational_d1_preds_points_A.parquet`, conferido contra o quadro da H50 como na H129; `ne_tsfm_chronos2/C9_8920ba36bed4.parquet`). Nada é recalculado.
- **M:** a H129, `ne_c9_a_blend.blend(A, C9, 0,5)`.
- **Mh** (primário): `shadow.hl_bias_correct` sobre os quantis crus de M, com as regras da H60, as mesmas da H124:
  - o erro é `y − q0.5` cru de M;
  - a janela são os dias de emissão D−2..D−61 (K = 60);
  - a célula é o bloco de 6 h-alvo × o terço do q0.5 cru de M na linha (12 células);
  - λ = 48 de encolhimento para o viés da janela inteira;
  - o deslocamento é β · m_c em q0.1, q0.5 e q0.9, recortado em [0; `reference_capacity()["eol"]`] e reordenado.
- **Mhp** (placebo): Mh com o mesmo β e os mesmos cortes, mas com o erro de cada dia de emissão deslocado **28 dias** para a frente antes da janela (`ne_points_bias.placebo_correct`, `lag = 28`). A janela de D lê as emissões D−30..D−89. Separa o viés recente de um deslocamento médio estável.
- **Ah** (descritivo): a H124, `hl_bias_correct` sobre A com as escolhas congeladas da H124 (cortes 10409 e 15316 MW, β = 0,75). É a correção da receita servida, sem combinar.
- Todos passam pela mesma entrega de produção da H129 (`ne_ifs_ens.deliver`: `mondrian_median_aci` sobre os resíduos do próprio braço, grade de 99 níveis, corte na capacidade SIGA). Os braços corrigidos recalibram com os próprios resíduos corrigidos, como as sombras `ne_bias_hl` e `ne_scale_hl`.
- As linhas pontuadas são as da H129 (`ne_wind_union.align`), em que todos os braços têm valor finito. O placebo exige a linha de 28 dias antes só na janela, não na linha pontuada, e por isso não tira nenhuma linha.

### Parâmetros livres: só os cortes e o β, escolhidos em 2025 (a regra da H60/H124)

- Cortes `c1 < c2`: os terços do q0.5 cru de M nas linhas com `y` das emissões de 2025-01-01 a 2025-12-31 (`ne_bias_hl.terciles`), arredondados ao MW.
- β na grade {0,25; 0,5; 0,75; 1,0}: o de menor RMSE do q50 nessas mesmas linhas, com empate para o menor β (`ne_bias_hl.train`, `choose_beta`).
- São 4 pontuações de seleção, sem teste. K, λ, o bloco, as classes, a grade e a defasagem do placebo **não** são ajustados.
- As escolhas são impressas e gravadas no resultado antes de qualquer métrica de 2026, numa execução própria (`--stage train`).

### Portão G136 (dias de emissão de 2026-01-01 a 2026-10-11, com as escolhas de 2025)

Passa só se valerem os seis itens:

1. **CRPS completo**, Mh contra M: o ganho tem IC 95 % de bloco móvel de 7 dias **> 0** (`algo_gate.block_skill_ci`, 1000 sorteios, semente 0).
2. **Mediana no total:** |P(y ≤ q50)_Mh − 0,5| < |P(y ≤ q50)_M − 0,5|, nas linhas de 2026 (estimativa pontual).
3. **Mediana mês a mês:** a média, sobre os meses-alvo de 2026, de |P(y ≤ q50) do mês − 0,5| é menor em Mh que em M. Cada mês pesa igual. O mês é o da **data-alvo**, que é a recomendação da H135.
4. **Cobertura** do intervalo entregue de 80 % de Mh entre **0,78 e 0,82**.
5. **Nenhum mês pior:** em nenhum mês-alvo de 2026, Mh contra M tem ganho de CRPS com IC 95 % inteiro < 0. O IC vem de um **bloco móvel circular** de 7 dias dentro do mês (1000 sorteios, semente 0), também recomendação da H135: todo dia do mês tem a mesma chance de ser sorteado.
6. **Placebo:** Mh contra Mhp, ganho de CRPS com IC 95 % de bloco de 7 dias **> 0**.

Contas: 4 na grade de 2025 (sem poder de veredito) e **1 veredito**, Mh contra M em 2026. Os itens 2 a 6 são condições do mesmo veredito, não comparações novas.

**Leitura:** passou, "a correção recente tira o viés sazonal de M", e a próxima etapa é uma decisão do autor (uma sombra ao lado da `ne_c9_a_blend`, H134). Não passou, nada muda. A leitura dá o primeiro item que falhou, na ordem 1 a 6.

### Descritivo (fora do portão, sem veredito)

- Mh contra A, contra o C9 e contra Ah em 2026, em CRPS completo e RMSE do q50, com IC de bloco de 7 dias.
- KS e χ² do PIT entregue de A, M, Mh e Mhp em 2026, com o p de bloco (`pit_uniformity`).
- P(y ≤ q50) mês a mês de A, M, Mh e Mhp em 2026, pelo mês da data-alvo.
- Os mesmos números de 2025, onde o β foi escolhido (só descrevem).
- Viés médio q50 − y por mês, de M e de Mh.

### Execução e proveniência

- Script `scripts/experiments/ne_m_season_bias.py`, criado depois deste commit, com `--stage train` (as escolhas de 2025, nada de 2026) e `--stage gate`. Teste `tests/experiments/test_ne_m_season_bias.py` com casos feitos à mão:
  - o IC circular, com perdas iguais e com um caso pequeno conferido sem o código;
  - cada item do portão sozinho reprovando;
  - o item 3 calculado pelo mês da data-alvo.
- Só caches locais (`NEML_NWP_OFFLINE=1`), com `nice`. Sem Chronos, sem rede, sem retreino.
- O resultado grava o load average, o `git_sha`, o sha256 deste pré-registro (`algo_gate.prereg_sha`) e o sha256 dos caches de entrada.
- **Reprodução:** uma revisão independente (Opus) refaz todos os números do resultado. O resultado é gerado numa worktree limpa, no commit do código.

### O que esta hipótese não faz

- Não muda `config/serving.toml`, as sombras nem `eval_protocol.toml`.
- Não usa rótulo de mês, estação ou época do ano em nenhuma regra.
- Não testa outro K, outro λ, outro bloco, outras classes nem a escala constante da H124 (S) sobre M.

### Limitações declaradas antes

- **Período já visto.** A ideia nasce do descritivo de 2026 da H129. O β e os cortes vêm só de 2025, mas a escolha de corrigir M foi feita sabendo que a mediana de M fica alta de abril a agosto de 2026.
- **`y` atual do ONS**, não o publicado às 13:00 de D, igual para todos os braços.
- **O atraso da correção.** A janela de 60 dias acompanha o viés com cerca de um mês de atraso. Uma virada rápida de estação (como de dezembro para janeiro) pode piorar o mês da virada. O item 5 existe para pegar isso.

## Como rodar

```
NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \
    .venv/bin/python scripts/experiments/ne_m_season_bias.py --stage train
NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \
    .venv/bin/python scripts/experiments/ne_m_season_bias.py --stage gate
```

## Resultado

Gerado por `scripts/experiments/ne_m_season_bias.py --stage gate` no commit `16406a50852a` (árvore suja: False; worktree `wt136b`). Pré-registro sha256 `73e06c2c2822ea3799102b03c53c5b77bf29fa763854b75ead039cc91bfe731b`. Caches sha256: A `a309a245808762b4…`, C9 `cf0742105ea222eb…`, P `8e85fe1969fc8e5e…`. Horas pontuadas 15414 em 646 dias (365 de 2025, 281 no portão). Carga (1, 5, 15 min) no início [17.99, 20.43, 16.73] e no fim [16.13, 19.86, 16.62].

### Escolhas de 2025 (`--stage train`, congeladas antes de qualquer número de 2026)

Cortes 10015 e 14959 MW (terços do q0.5 cru de M em 2025, 8760 horas). RMSE do q50 de M corrigido em 2025 por β: 0.25: 1649.1; 0.5: 1642.1; 0.75: 1644.2; 1: 1655.6 (cru 1665.2). **β = 0.5**.

### Portão G136 (2026-01-01..2026-10-11)

| item | número | vale? |
|---|---|---|
| 1. CRPS completo, Mh contra M, IC > 0 | +1.08 % [+0.00; +1.91] | vale |
| 2. mediana mais perto de 0,5 que M, no total | Mh 0.527 [0.493; 0.562]; M 0.549 [0.508; 0.590] | vale |
| 3. média mês a mês de |P(y ≤ q50) − 0,5| menor que a de M (mês-alvo) | Mh 0.052; M 0.080 | vale |
| 4. cobertura de 80 % de Mh em [0,78; 0,82] | 0.803 [0.778; 0.824] | vale |
| 5. nenhum mês-alvo com Mh contra M inteiro < 0 (bloco circular) | 2026-01: +1.12 % [-1.79; +2.81]; 2026-02: +0.66 % [-4.23; +3.67]; 2026-03: -0.17 % [-1.98; +1.50]; 2026-04: +1.02 % [-1.16; +3.26]; 2026-05: +2.06 % [-0.35; +4.13]; 2026-06: +2.00 % [+0.92; +3.06]; 2026-07: +0.88 % [-1.50; +3.70]; 2026-08: +1.27 % [-1.72; +4.12]; 2026-09: +1.02 % [-0.69; +2.65]; 2026-10: +1.45 % [-0.60; +3.70] | vale |
| 6. Mh contra o placebo Mhp, IC > 0 | +0.34 % [-0.13; +0.90] | não vale |

**G136 não vale** (primeiro item que falhou: 6. Mh contra o placebo Mhp, IC > 0).

### Braços (descritivo)

| braço | CRPS 2025 (MW) | CRPS 2026 (MW) | RMSE q50 2026 (MW) | P(y ≤ q50) 2026 | cobertura 2026 |
|---|---|---|---|---|---|
| A, `ne_points` | 1032.9 | 943.6 | 1827.8 | 0.641 [0.588; 0.698] | 0.803 [0.779; 0.826] |
| C9, Chronos-2 | 953.1 | 917.3 | 1656.9 | 0.451 [0.414; 0.485] | 0.803 [0.778; 0.827] |
| M, H129 (0,5 · C9 + 0,5 · A) | 906.4 | 844.9 | 1572.6 | 0.549 [0.508; 0.590] | 0.804 [0.779; 0.826] |
| Mh, correção por célula sobre M | 908.9 | 835.8 | 1521.4 | 0.527 [0.493; 0.562] | 0.803 [0.778; 0.824] |
| Mhp, placebo (erro de 28 dias antes) | 905.0 | 838.7 | 1536.2 | 0.535 [0.497; 0.577] | 0.803 [0.778; 0.824] |
| Ah, a correção da H124 sobre A | 1025.2 | 893.6 | 1642.0 | 0.549 [0.500; 0.602] | 0.806 [0.781; 0.827] |

| Mh contra | CRPS 2026 | RMSE q50 2026 | CRPS 2025 |
|---|---|---|---|
| M | +1.08 % [+0.00; +1.91] | +3.26 % [+2.00; +4.15] | -0.28 % [-1.29; +0.85] |
| Mhp | +0.34 % [-0.13; +0.90] | +0.96 % [+0.26; +1.65] | -0.43 % [-1.52; +0.57] |
| A | +11.42 % [+8.08; +14.51] | +16.76 % [+12.84; +20.39] | +12.01 % [+7.93; +16.45] |
| C9 | +8.88 % [+6.31; +11.74] | +8.18 % [+5.13; +11.34] | +4.64 % [+0.13; +8.47] |
| Ah | +6.47 % [+3.83; +8.77] | +7.34 % [+4.51; +9.85] | +11.34 % [+7.95; +14.81] |

### Mediana e viés por mês-alvo (2026)

| mês | horas | P(y ≤ q50) A | M | Mh | Mhp | viés q50 − y M (MW) | Mh (MW) |
|---|---|---|---|---|---|---|---|
| 2026-01 | 720 | 0.475 | 0.415 | 0.440 | 0.407 | -364 | -287 |
| 2026-02 | 672 | 0.393 | 0.432 | 0.473 | 0.451 | -484 | -275 |
| 2026-03 | 744 | 0.593 | 0.520 | 0.551 | 0.560 | -88 | +92 |
| 2026-04 | 558 | 0.695 | 0.572 | 0.609 | 0.652 | +213 | +282 |
| 2026-05 | 744 | 0.774 | 0.597 | 0.558 | 0.594 | +321 | +232 |
| 2026-06 | 720 | 0.771 | 0.633 | 0.576 | 0.610 | +535 | +340 |
| 2026-07 | 744 | 0.772 | 0.590 | 0.495 | 0.517 | +475 | +212 |
| 2026-08 | 744 | 0.770 | 0.653 | 0.571 | 0.574 | +555 | +305 |
| 2026-09 | 720 | 0.581 | 0.554 | 0.515 | 0.499 | +381 | +158 |
| 2026-10 | 288 | 0.465 | 0.469 | 0.451 | 0.444 | +319 | +110 |
| média de \|P − 0,5\| | | 0.162 | 0.080 | 0.052 | 0.071 | | |

### PIT entregue em 2026 (descritivo)

| braço | KS | p (bloco) | p do χ² (bloco) |
|---|---|---|---|
| A | 0.142 | 0.001 | 0.001 |
| M | 0.050 | 0.028 | 0.050 |
| Mh | 0.029 | 0.240 | 0.253 |
| Mhp | 0.036 | 0.136 | 0.224 |

## Leitura

Escrita à mão depois do resultado. Os números são os das tabelas acima e os do `ne_m_season_bias.json`. Nada muda em produção, nas sombras ou no protocolo.

**O G136 não vale: o placebo ganha quase o mesmo.** A correção por célula sobre M acerta em cinco dos seis itens:

- o CRPS cai 1,08 % [+0,00; +1,91] contra M;
- a mediana vai de 0,549 para 0,527;
- a média mês a mês de |P(y ≤ q50) − 0,5| cai de 0,080 para 0,052;
- a cobertura fica em 0,803;
- nenhum mês-alvo piora.

Mas a mesma correção com o erro de 28 dias antes (Mhp) chega a quase o mesmo lugar: Mh contra Mhp dá +0,34 % [−0,13; +0,90]. O ganho vem de um deslocamento de nível que muda devagar, não da informação recente do erro, e é isso que o placebo existe para separar. No RMSE do q50, Mh ganha do placebo (+0,96 % [+0,26; +1,65]), mas o pré-registro pede o CRPS.

**O item 1 passa no limite.** O limite inferior é 2,4e-5 com a semente 0 pré-registrada. Na revisão, ele ficou > 0 com as 500 sementes testadas (mediana +0,13 %; a semente 0 é a 2ª menor). Com 10.000 sorteios, fica +0,13 %. O item 6 falha com as 200 sementes testadas, e o maior limite inferior foi −0,08 %. O veredito não depende da semente. Em 2025, onde o β foi escolhido, Mh nem ganha de M (−0,28 % [−1,29; +0,85]).

**O que a correção faz com o viés sazonal** (descritivo, não muda o veredito):

- Ela corta o viés de abril a outubro mais ou menos pela metade. Junho vai de +535 para +340 MW, e agosto de +555 para +305 MW.
- A mediana de julho chega a 0,495 e a de setembro a 0,515.
- Abril piora (0,572 → 0,609), porque a janela de 60 dias ainda carrega a virada de março. É o atraso que as limitações já previam.
- O PIT de Mh passa (KS 0,029, p de bloco 0,240), contra o de M, que rejeita (0,050, p 0,028). Mas o de Mhp também passa (0,036, p 0,136).
- Como a H135, esta correção melhora a calibração agregada sem mostrar que a informação recente é a causa.

**Conferências:**

- **Worktree limpa:** o resultado foi gerado no commit `16406a5` numa worktree sem mudanças em `scripts` e `src`, com os caches por link. A primeira passada, em `8df47ee`, deu um `results` idêntico; a correção `16406a5` só tira do relatório o caminho do scratchpad, cujos ids hexadecimais o `test_results_hashes` lia como commits.
- **Determinismo contra a execução anterior:** uma segunda passada no repositório principal deu um `results` idêntico ao da worktree.
- **Revisão independente** (Opus, depois do resultado), por um caminho próprio: a correção e o placebo por força bruta, e CRPS, IC de bloco móvel e circular, meses-alvo e KS reescritos à mão. 203 de 203 números batem, e as 38 linhas das tabelas batem com o JSON.
  - As escolhas de 2025 saem iguais com a série cortada em 2025-12-31.
  - Ruído no `y` de uma emissão só move Mh nos dias D+2..D+61 e Mhp nos D+30..D+89. Nenhum vazamento, nada bloqueante.
- **Testes:** 5 casos feitos à mão. Os mutantes do bloco sem volta e do mês da emissão no lugar do mês-alvo deixam testes vermelhos.

### Limitações

- **Período já visto.** A ideia nasceu do descritivo de 2026 da H129. A mediana mês a mês de M em 2026 era conhecida.
- **Um placebo de 28 dias.** O placebo separa a informação recente de um nível estável. Não separa a correção por célula de um deslocamento global de nível: um β · viés médio de M sem células não foi testado.

### Decisões em aberto para o autor

Nenhuma nova. A `ne_c9_a_blend` (H134) segue sendo a sombra da combinação, sem correção. Um deslocamento de nível lento sobre M (o que o Mhp sugere) seria outro registro e mudaria pouco: o CRPS de Mhp em 2026 é 838,7 MW, contra 844,9 MW de M.
