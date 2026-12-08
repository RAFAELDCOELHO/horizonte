# Escala da combinação M pelo corte planejado do ONS na eólica do NE, H145

## Pré-registro

Escrito em 2026-11-06, à noite, **antes** de qualquer código deste estudo e de qualquer número dos braços novos (R, Rs e Rl, abaixo). Pedido: o próximo passo apontado pela H144 (`ne_m_level_drift.md`), via a sessão 7e. Li antes os docs da H129, H136, H137, H140 (inteiro, com o desvio, a Leitura e a revisão) e H144. O período é o de desenvolvimento, já visto (`config/eval_protocol.toml`, `holdout.development`, `usable_for_promotion = false`). Nada muda em serving, nas sombras, em `config/` ou nos workflows. Se o portão passar, o que ele autoriza é pedir ao autor uma sombra. sha256: `algo_gate.prereg_sha` sobre este documento.

### O que já foi visto (declarado antes; o portão de 2026 não é dado virgem)

- **H129** (`ne_c9_a_blend.md`): M = 0,5 · C9 + 0,5 · A dos quantis crus, entregue por `ne_ifs_ens.deliver`. Em CRPS de 2026: A 942,8 MW, M 843,2 MW.
- **H136** (`ne_m_season_bias.md`): a correção de nível por célula sobre M (Mh) ganha de M (+1,08 % [+0,00; +1,91]), mas não do placebo de 28 dias (+0,34 % [−0,13; +0,90]). O ganho é um nível que muda devagar.
- **H140** (`ne_c9_a_blend_regime.md`, rejeitada): o plano do ONS, usado para escolher o peso do C9 por regime (τ e pesos de 2025), corrige a mediana nos dias de corte alto, mas piora o CRPS: R × M −1,23 % [−2,66; −0,04]. Os mesmos pesos em dias sorteados ficaram melhores (845,7 contra 853,6 MW). **Viu-se em 2026:** P(y ≤ q50) de M é 0,603 no regime de corte planejado alto e 0,498 no baixo. Ou seja, em 2026 M superestima mais nos dias de plano alto.
- **H144** (descritivo, em 2024-10-01..2026-10-11, **o portão de 2026 incluído**):
  - o erro diário de M (`y − q0.5`) correlaciona com `plan_ser_dia`: r −0,316 diário e −0,614 nas médias de 28 dias;
  - a capacidade SIGA não correlaciona;
  - a memória do erro é curta: a ACF entra na banda no lag 9;
  - qualquer correção de nível tira o viés médio, por isso o placebo de 28 dias empatava.
- **Consequência:** a direção do efeito (mais corte planejado → M superestima mais) já foi vista nos dados do portão. Um "vale" aqui é, no máximo, **candidata a sombra**. A prova que conta seria prospectiva: os dias depois de 2026-10-11, com as cópias ao vivo do plano. Ela fica fora deste estudo.

### Qual desenho, e por quê

Dos dois desenhos propostos pela coordenação, escolho **(i), uma escala pelo corte planejado sobre os quantis crus de M**, e não (ii), o plano como feature num novo treino de A. Os motivos:

1. **Dados.** O consolidado do plano começa em 2024-10-01. Uma feature de A teria cerca de 3 meses de plano no treino antes de 2025 e 15 antes de 2026, contra o histórico longo de A. A árvore aprenderia o plano numa fração pequena das linhas.
2. **Custo.** (ii) pede retreinar A (pesado e fora de slot). (i) roda nos caches da H129, H136 e H140 em cerca de 1 min de CPU.
3. **Mecanismo.** `plan_ser_dia` é a fração do previsto que o ONS planeja cortar em D. O corte tira geração na proporção do que haveria, então o termo natural é multiplicativo: `y ≈ q · (1 − γ · p)`.

**Por que é diferente da H140:**
- a H140 mudava o **peso** entre C9 e A por um limiar τ, com os pesos fixados num ano (2025). Essa escolha anual não se repetiu em 2026;
- aqui não há limiar, regime, peso nem parâmetro escolhido num ano. O plano entra contínuo e multiplica os quantis de M;
- o único coeficiente, γ, é reajustado **a cada dia de emissão** nos últimos 60 dias, como as correções da H60/H124/H136 em produção.

**Por que é diferente da H136:**
- não há termo de nível (intercepto): num dia de plano zero, R é M;
- o efeito do nível que γ absorver (porque p > 0 na maior parte dos dias) é controlado pelo placebo de plano embaralhado, que tem a mesma distribuição de p.

### O sinal (só informação disponível às 13:00 de D)

- `p_D` = `plan_ser_dia` da eólica do NE para o dia de emissão D, pelo `plan_cut_state.plan_columns` com a série do mundo da H136/H144 (`ne_m_season_bias.load()`), exatamente o sinal da H140 e da H144. É o plano **de D** (publicado em D−1, entre 17 e 21 h, conforme as cópias ao vivo), igual nas 24 horas-alvo de D+1.
- Um dia sem plano válido tem `p_D` ausente.

### Braços (as linhas, os caches e a entrega da H129; nada recalculado além disso)

- **A, C9, M:** como na H129, pelo `ne_m_season_bias.load()` (os caches com sha256 conferidos).
- **R (o candidato):** para cada dia de emissão D:
  1. **γ̂_D por mínimos quadrados sem intercepto**, nas linhas horárias de M com `y` finito e `p` presente, dos dias de emissão **D−2..D−61** (K = 60, a janela da H60/H124/H136; D−1 e D ficam fora porque o `y` de D+1 e de D não existe às 13:00 de D). Com `u = q0.5 − y` e `x = p · q0.5`: `γ̂ = Σ x·u / Σ x²`, **recortado em [0; 1]**. O recorte é físico: uma fração do corte planejado que vira superestimativa, nem negativa nem acima do plano. Com menos de 30 dias de emissão na janela, γ̂_D = 0.
  2. **Fator** `f_D = 1 − γ̂_D · p_D`. Com `p_D` ausente, f_D = 1.
  3. `q0.1, q0.5, q0.9 ← f_D · q` dos quantis **crus** de M, recortados em [0; `reference_capacity()["eol"]`] e reordenados (como o Mh da H136).
  4. A mesma entrega de produção da H129 (`ne_ifs_ens.deliver`, sobre os resíduos do próprio braço), como o Mh da H136.
- **Rs (placebo 1, plano embaralhado):** R com `p` trocado por `p_{π(d)}`, onde π é uma permutação única dos dias de emissão com plano (`numpy.random.default_rng(0).permutation`, de 2024-10-01 a 2026-10-11). O sinal trocado é usado tanto no ajuste de γ̂ quanto no fator. Mesma distribuição de p e mesmo nível absorvível; perde só a ligação entre o plano e o dia. **Separa o plano do nível**, que é a falha da H136.
- **Rl (placebo 2, plano de 28 dias antes):** R com `p_d` trocado por `p_{d−28}` (no ajuste e no fator). Com `p_{d−28}` ausente, o dia não entra no ajuste e f = 1. Guarda a parte lenta do plano e perde a do dia. **Separa a informação do dia de uma coincidência lenta**, a outra falha da H136.
- As linhas pontuadas são as da H129 (`ne_wind_union.align` sobre P, A, C9 e M, como na H136/H140). R, Rs e Rl são finitos onde M é, então não tiram linha.

### Parâmetros livres: nenhum escolhido pelos números

K = 60, o recorte [0; 1], o mínimo de 30 dias, a semente do placebo e a defasagem de 28 dias vêm de estudos anteriores ou do mecanismo, fixados agora. γ̂ é parte do método (reajustado a cada dia, só com o passado). Não há grade, nem 2025 de escolha. 2025 só descreve.

### Portão G145 (dias de emissão de 2026-01-01 a 2026-10-11; m = 1)

Vale se, ao mesmo tempo:

1. **CRPS completo**, R contra M: ganho com IC 95 % de bloco móvel de 7 dias (`algo_gate.block_skill_ci`, 1000 sorteios, semente 0) com limite inferior **> 0**;
2. **placebo de plano embaralhado:** R contra Rs, mesma conta, limite inferior **> 0**;
3. **placebo de 28 dias:** R contra Rl, mesma conta, limite inferior **> 0**;
4. **nenhum mês pior:** em nenhum mês **da data-alvo** de 2026, R contra M tem IC 95 % de bloco **circular** de 7 dias (`ne_m_season_bias.circular_skill_ci`, 1000 sorteios, semente 0) inteiro abaixo de 0;
5. **cobertura** do intervalo entregue de 80 % de R entre 0,78 e 0,82;
6. **integridade:**
   - A e M reproduzem os CRPS de 2026 da H129 (942,8 e 843,2 MW, |Δ| < 0,05);
   - R com γ̂ forçado a 0 é M bit a bit.

Rótulos:
- vale → **candidata a sombra** (rótulo máximo; declarar é decisão do autor; a confirmação seria prospectiva);
- não vale, com o limite superior do item 1 < 0 → **rejeitada**;
- o resto → **inconclusiva**.

A leitura dá o primeiro item que falhou, na ordem de 1 a 6.

Contas: 0 de seleção e **1 veredito**. Os itens 2 a 6 são condições do mesmo veredito (teste de interseção-união), não comparações novas.

### Descritivo (fora do portão)

- Os mesmos números de 2025, só descrevendo, nada escolhido lá.
- A distribuição de γ̂_D em 2026: quantis, a fração de dias em 0 e em 1 e a série por mês.
- CRPS, RMSE do q50, P(y ≤ q50) e KS do PIT de R, M, Rs e Rl, no total e por mês-alvo de 2026.
- R contra M:
  - por regime de plano da H140 (τ = 0,0480 fixado lá, nenhum limiar novo);
  - nas horas com e sem corte **realizado** (`standard_metrics.cut_state`: corte > 1 % da capacidade). O realizado não entra em escolha nenhuma.

### Hora de publicação do plano (o desvio da H140, mantido)

- O código lê o **consolidado histórico** (`data/raw/ons_programacao/xprev/`), que não guarda a hora de publicação.
- O ONS regrava arquivos: cerca de 5 % dos arquivos dos últimos 60 dias foram regravados depois de começado o dia-alvo (`plan_cut_state.md`, 2026-10-22).
- A revisão da H140 conferiu as 20 cópias ao vivo de 2026-10-18 a 11-06: todas com `last_modified` em D−1, a mais tardia 15,9 h antes das 13:00 de D. A paridade com o consolidado em 10-18 deu Δ = 0.
- Os dias deste estudo (2025-01..2026-10-11) **não** têm cópia ao vivo. Num dia regravado, o consolidado pode carregar uma revisão posterior à emissão. Isso **favoreceria R** (e os dois placebos menos), e não é mensurável aqui.
- Por isso um "vale" depende da confirmação prospectiva com as cópias ao vivo. A revisão repete as duas verificações da H140 nas cópias ao vivo existentes no dia do resultado.

### Fora do escopo

- O desenho (ii) (o plano como feature de A, com retreino) e qualquer termo de nível ou intercepto.
- Outro K, outro recorte, outro mínimo; γ por hora, bloco ou quantil; outro sinal (`plan_sin_dia`, `plan_ret_h`, nível previsto, corte realizado de D−1); outra defasagem do placebo.
- Recalcular A, C9 ou o calibrador; rede; `src/`, `config/`, serving e workflows.
- Execução única: um erro de código corrigido e re-executado fica em "Desvios"; nada acima muda depois de ver um número.

### Execução e proveniência

- Script `scripts/experiments/ne_m_plan_scale.py`, criado depois deste commit. Testes em `tests/experiments/test_ne_m_plan_scale.py`, com casos feitos à mão:
  - γ̂ por conta manual num caso de 3 linhas;
  - o recorte em 0 e em 1;
  - f = 1 sem plano;
  - menos de 30 dias dá γ̂ = 0;
  - mudar o `y` de D−1 e de D não muda γ̂_D (sem look-ahead);
  - os placebos trocam o sinal no ajuste **e** no fator;
  - γ̂ = 0 dá M bit a bit;
  - cada item do portão reprovando sozinho;
  - mutantes que precisam ficar vermelhos.
- Só caches locais (`NEML_NWP_OFFLINE=1`), `nice -n 15`, uma execução, **no slot que a coordenação der**.
- O resultado grava o load average, o HEAD, o sha256 deste pré-registro e os sha256 dos caches. É gerado num worktree limpo no commit do código, com `data/` em symlink.
- Uma revisão independente (Opus) refaz os números por caminho próprio.

## Resultado

Gerado por `scripts/experiments/ne_m_plan_scale.py` no commit `c2711c4250ef` (scripts/src sujos: False; pasta `wt145`). Pré-registro sha256 `0a716bbdd9d6cf9747bfda6c2a021675c81c7b18059de22f7867f915367d4a23`. sha256 dos caches A `a309a245808762b4…`, sha256 C9 `cf0742105ea222eb…`, sha256 P `8e85fe1969fc8e5e…`. Quantis crus de M dentro de [0; capacidade]: False. Horas pontuadas 15294 em 643 dias (365 de 2025, 278 no portão). Carga (1, 5, 15 min) no início [8.45, 18.06, 27.56] e no fim [8.97, 16.71, 26.52].

### Portão G145 (2026-01-01..2026-10-11)

| item | número | vale? |
|---|---|---|
| 1. CRPS completo, R contra M, IC > 0 | -0.33 % [-1.77; +0.94] (846.0 contra 843.2 MW) | não vale |
| 2. R contra o placebo de plano embaralhado Rs, IC > 0 | -0.34 % [-1.68; +1.01] (Rs 843.1 MW) | não vale |
| 3. R contra o placebo de plano de 28 dias antes Rl, IC > 0 | +0.09 % [-1.14; +1.12] (Rl 846.7 MW) | não vale |
| 4. nenhum mês-alvo com R contra M inteiro < 0 (bloco circular) | 2026-01: -0.04 % [-0.65; +0.57]; 2026-02: -0.51 % [-0.99; -0.21]; 2026-03: +0.00 % [-0.15; +0.13]; 2026-04: +0.03 % [-0.26; +0.37]; 2026-05: +3.02 % [+0.18; +6.08]; 2026-06: -2.63 % [-6.21; +0.39]; 2026-07: -4.85 % [-12.32; +3.80]; 2026-08: +2.43 % [+0.08; +4.96]; 2026-09: +0.10 % [-3.83; +4.03]; 2026-10: -0.32 % [-1.65; +0.71] | não vale |
| 5. cobertura de 80 % de R em [0,78; 0,82] | 0.808 [0.780; 0.830] | vale |
| 6. integridade (A e M = H129; γ̂ = 0 dá M bit a bit) | A 942.82 e M 843.18 MW; γ̂ = 0 é M: True | vale |

**G145: inconclusiva** (primeiro item que falhou: 1. CRPS completo, R contra M, IC > 0).

### Braços (descritivo)

| braço | CRPS 2025 (MW) | CRPS 2026 (MW) | RMSE q50 2026 (MW) | P(y ≤ q50) 2026 | cobertura 2026 |
|---|---|---|---|---|---|
| A, `ne_points` | 1032.9 | 942.8 | 1829.1 | 0.639 [0.586; 0.697] | 0.804 [0.777; 0.826] |
| C9, Chronos-2 | 953.1 | 914.8 | 1653.7 | 0.450 [0.415; 0.484] | 0.804 [0.778; 0.827] |
| M, H129 | 906.4 | 843.2 | 1571.6 | 0.548 [0.507; 0.586] | 0.805 [0.781; 0.827] |
| R, M × (1 − γ̂·p) | 895.0 | 846.0 | 1557.0 | 0.490 [0.454; 0.525] | 0.808 [0.780; 0.830] |
| Rs, placebo (plano embaralhado) | 918.3 | 843.1 | 1557.8 | 0.507 [0.470; 0.543] | 0.810 [0.783; 0.832] |
| Rl, placebo (plano de 28 dias antes) | 915.8 | 846.7 | 1564.4 | 0.507 [0.470; 0.544] | 0.804 [0.778; 0.826] |

| R contra | CRPS 2026 | RMSE q50 2026 | CRPS 2025 | RMSE q50 2025 |
|---|---|---|---|---|
| M | -0.33 % [-1.77; +0.94] | +0.93 % [-0.31; +2.05] | +1.26 % [-2.29; +5.56] | +1.78 % [-2.55; +6.57] |
| Rs | -0.34 % [-1.68; +1.01] | +0.05 % [-0.90; +0.92] | +2.54 % [-0.59; +6.38] | +2.22 % [-1.33; +6.37] |
| Rl | +0.09 % [-1.14; +1.12] | +0.47 % [-0.20; +1.16] | +2.28 % [-1.27; +6.46] | +2.50 % [-1.56; +6.99] |
| A | +10.27 % [+6.80; +13.54] | +14.88 % [+10.57; +18.59] | +13.35 % [+7.19; +20.68] | +17.55 % [+10.00; +25.43] |

### γ̂ por braço (quantis 10/25/50/75/90; fração em 0 e em 1)

| braço | período | q10 | q25 | q50 | q75 | q90 | em 0 | em 1 |
|---|---|---|---|---|---|---|---|---|
| R | 2025 | 0.000 | 0.124 | 0.194 | 0.259 | 0.443 | 0.107 | 0.000 |
| R | 2026 | 0.000 | 0.113 | 0.181 | 0.241 | 0.344 | 0.180 | 0.000 |
| Rs | 2025 | 0.000 | 0.029 | 0.096 | 0.179 | 0.452 | 0.132 | 0.000 |
| Rs | 2026 | 0.000 | 0.000 | 0.146 | 0.228 | 0.274 | 0.257 | 0.000 |
| Rl | 2025 | 0.000 | 0.000 | 0.000 | 0.108 | 0.189 | 0.526 | 0.000 |
| Rl | 2026 | 0.000 | 0.000 | 0.002 | 0.260 | 0.310 | 0.500 | 0.000 |

Mediana de γ̂ de R por mês de emissão de 2026: 2026-01 0.053; 2026-02 0.189; 2026-03 0.000; 2026-04 0.000; 2026-05 0.224; 2026-06 0.342; 2026-07 0.349; 2026-08 0.221; 2026-09 0.168; 2026-10 0.167.

### Por mês-alvo (2026)

| mês | horas | CRPS M | R | Rs | Rl | RMSE M | R | P(y ≤ q50) M | R | KS M | R |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-01 | 720 | 818.6 | 818.9 | 821.3 | 816.5 | 1431.3 | 1433.9 | 0.415 | 0.408 | 0.113 | 0.111 |
| 2026-02 | 672 | 999.6 | 1004.7 | 999.5 | 999.4 | 1839.5 | 1847.4 | 0.432 | 0.429 | 0.076 | 0.076 |
| 2026-03 | 744 | 911.9 | 911.9 | 912.3 | 910.5 | 1624.9 | 1624.8 | 0.520 | 0.516 | 0.052 | 0.053 |
| 2026-04 | 438 | 758.4 | 758.2 | 753.5 | 757.8 | 1316.4 | 1317.3 | 0.555 | 0.553 | 0.097 | 0.093 |
| 2026-05 | 744 | 810.3 | 785.8 | 805.1 | 808.3 | 1443.2 | 1404.2 | 0.597 | 0.546 | 0.104 | 0.070 |
| 2026-06 | 720 | 762.9 | 783.0 | 759.5 | 760.9 | 1454.1 | 1431.7 | 0.633 | 0.521 | 0.142 | 0.044 |
| 2026-07 | 744 | 876.1 | 918.6 | 867.7 | 895.9 | 1727.3 | 1734.1 | 0.590 | 0.492 | 0.092 | 0.071 |
| 2026-08 | 744 | 748.4 | 730.2 | 747.1 | 752.3 | 1468.6 | 1393.0 | 0.653 | 0.505 | 0.154 | 0.054 |
| 2026-09 | 720 | 834.0 | 833.2 | 843.8 | 847.0 | 1569.6 | 1552.2 | 0.554 | 0.474 | 0.071 | 0.045 |
| 2026-10 | 288 | 959.7 | 962.8 | 980.6 | 966.7 | 1859.1 | 1848.2 | 0.469 | 0.444 | 0.070 | 0.112 |

### Por regime de plano da H140 (τ = 0.047974, a mediana de 2025 do sinal, como lá) e por corte realizado (2026)

| recorte | dias | R contra M (CRPS) | CRPS M | R | Rs | Rl | P(y ≤ q50) M | R |
|---|---|---|---|---|---|---|---|---|
| regime alto | 130 | -1.09 % [-4.24; +1.75] | 839.6 | 848.8 | 841.0 | 848.5 | 0.603 | 0.494 |
| regime baixo | 148 | +0.35 % [+0.03; +0.80] | 846.4 | 843.4 | 845.0 | 845.2 | 0.498 | 0.486 |
| horas com corte realizado | | -0.71 % [-2.76; +0.99] | | | | | | |
| horas sem corte realizado | | +0.41 % [-0.32; +1.45] | | | | | | |

### PIT entregue em 2026 (descritivo)

| braço | KS | p (bloco) | p do χ² (bloco) |
|---|---|---|---|
| A | 0.140 | 0.001 | 0.001 |
| M | 0.049 | 0.030 | 0.058 |
| R | 0.014 | 0.764 | 0.654 |
| Rs | 0.017 | 0.683 | 0.843 |
| Rl | 0.014 | 0.799 | 0.792 |

### Leitura (descritiva, não é veredito)

Os números abaixo vêm das tabelas acima.

- **O G145 é inconclusivo.**
  - R contra M dá −0,33 % [−1,77; +0,94] em CRPS. O intervalo inclui o zero dos dois lados, então R não é rejeitada, mas também não ganha.
  - Os placebos também não perdem: R contra Rs dá −0,34 % [−1,68; +1,01] e R contra Rl +0,09 % [−1,14; +1,12].
  - O item 4 também falharia: fevereiro dá −0,51 % [−0,99; −0,21].
- **A mediana fica calibrada, mas o CRPS não melhora.**
  - P(y ≤ q50) vai de 0,548 em M para 0,490 em R. O KS do PIT vai de 0,049 (p de bloco 0,030) para 0,014 (0,764).
  - O placebo de plano embaralhado chega perto: 0,507 e KS 0,017, com CRPS 843,1 contra 846,0 de R.
  - A leitura coerente com esse empate (uma interpretação, não um número): o fator f ≤ 1 só reduz M, e o γ̂ absorve a superestimativa média de M. A calibração não vem do plano do dia.
  - É a lição da H136 e da H140: tirar o viés da mediana não basta para ganhar em CRPS.
- **Onde o plano do dia pesa, R perde na estimativa pontual.** Nenhum dos ICs abaixo exclui o zero, exceto o do regime baixo.
  - Nos dias de plano alto, R contra M dá −1,09 % [−4,24; +1,75], com CRPS 848,8 contra 839,6. Nos de plano baixo dá +0,35 % [+0,03; +0,80].
  - Por mês-alvo: maio +3,02 % e agosto +2,43 %, contra junho −2,63 % e julho −4,85 %.
  - O γ̂ mediano de R em 2026 é 0,181 e sobe a 0,342–0,349 em junho e julho, justamente os meses em que R perde na estimativa pontual (γ̂ por mês de emissão, a perda por mês-alvo).
- **Integridade.** As linhas são as da H129 (15 294 horas, 278 dias no portão), e A e M reproduzem 942,82 e 843,18 MW. Os quantis crus de M saem de [0; capacidade] em algumas linhas, só no q0.1 e no q0.9: o q0.5 cru fica todo dentro. O recorte muda o R0 cru, mas o R0 **entregue** é M bit a bit, porque o calibrador da eólica (`mondrian_median_aci`) usa só os resíduos do q0.5.
- **Fica:** com estes dados e este desenho, o plano de D usado como escala sobre M não melhora o CRPS em 2026. Nada vai para sombra. A revisão independente (abaixo) reproduziu todos os números.

## Desvio do pré-registro

**2026-11-06, depois do código (`80080cf`) e antes de qualquer número deste estudo.** Uma revisão do código (Opus, só leitura, sem carregar os caches) achou três pontos. O texto do pré-registro fica como está, e o sha `0a716bbd` não muda.

1. **As linhas pontuadas.**
   - O pré-registro diz "as linhas da H129 (`ne_wind_union.align` sobre P, A, C9 e M, como na H136/H140)". Só que a H136 e a H140 não pontuam as mesmas linhas.
   - A H129 alinha também o seu placebo Mp, o C9 de 7 dias antes, e por isso fica com 15 294 horas, 278 dias no portão. A H140 fez igual, de propósito.
   - A H136 não alinhou o Mp e ficou com 15 414 horas e 281 dias. Nessas linhas, A e M valem 943,6 e 844,9 MW, não 942,8 e 843,2.
   - Do jeito que estava, o item 6 reprovaria por uma questão de linhas, não de método.
   - **Leitura que vale**, a única coerente com "as da H129" e com os números do item 6: o align inclui o Mp da H129, só para definir as linhas, como na H140. Uma guarda no código para a execução se R, Rs, Rl ou R0 tirarem ou acrescentarem linhas em relação ao align de P, A, C9, M e Mp.
2. **O intervalo da permutação.** O código permutava todos os dias de emissão de M que têm plano. Agora ele para alto se algum desses dias cair fora de 2024-10-01..2026-10-11, o intervalo escrito no pré-registro.
3. **O τ do descritivo por regime** passa a ser `ne_c9_a_blend_regime.tau_2025(p)` em vez da constante arredondada 0,047974. A execução grava os dois e confere se batem. Só o descritivo usa τ.

A revisão também apontou duas lacunas nos testes: uma semente trocada no placebo e um sinal constante no teste do braço. Foram acrescentados dois testes, e os dois mutantes correspondentes ficaram vermelhos.

## Revisão (Opus, 2026-11-06)

Revisão independente, por caminho próprio, num worktree congelado em `bf19020` (`data/` em symlink). Uma execução só: 54,7 s de CPU e 65,2 s de parede, `nice -n 15`, uma thread, offline. A carga era 13,5 / 14,6 / 22,6 no início e 17,5 / 15,3 / 22,3 no fim. O script da revisão não importa `ne_m_plan_scale`.

- **Reaproveitado:** a carga (`ne_m_season_bias.load`), o plano (`plan_cut_state.plan_columns`), a entrega (`ne_ifs_ens.deliver`), o Mp, o `align` e o CRPS denso.
- **Recalculado com código próprio:**
  - γ̂, num laço com as datas explícitas D−61..D−2;
  - o fator, o recorte e a ordenação;
  - Rs e Rl;
  - os sorteios de bloco móvel e circular;
  - os ICs de média;
  - o PIT aleatorizado e o KS.
- **Todos os números do resultado reproduzem** na precisão publicada:
  - os 6 itens e o rótulo "inconclusiva";
  - R × M −0,33 % [−1,77; +0,94]; o ponto conferido à mão é 1 − 845,96/843,18 = −0,330 %;
  - R × Rs −0,34 % [−1,68; +1,01] e R × Rl +0,09 % [−1,14; +1,12];
  - os 10 meses, com fevereiro −0,51 % [−0,99; −0,21], e a cobertura 0,808;
  - a integridade: A 942,82, M 843,18 e R0 = M;
  - 15 294 horas e 643 dias, com a guarda de linhas certa, e τ 0,047974;
  - as tabelas de braços, R contra os outros, γ̂, mês-alvo, regime, corte realizado (4 405 horas com corte e 2 129 sem) e PIT.
- **Código × pré-registro e desvio:**
  - a janela é D−61..D−2, e o `y` mais recente nela é o de D−1;
  - o plano de D é constante nas 24 horas;
  - a permutação usa 736 dias com plano, de 2024-10-01 a 2026-10-11;
  - os meses-alvo estão no horário local (UTC−3).

  Não há look-ahead, vazamento nem erro de lógica. O sha do pré-registro é `0a716bbd` em `a375aed` e em `bf19020`.
- **Redação:** três frases da Leitura foram ajustadas depois da revisão, sem mudar nenhum número: "perto" no lugar de "mesmo lugar", "na estimativa pontual" e a causa de R0 = M.
- **Observações descritivas:**
  - os quantis de γ̂ de 2026 usam 284 dias de calendário, 3 deles sem emissão. Contando só os dias de emissão, a mediana de R é 0,182, não 0,181;
  - 3 dias de emissão do portão não têm plano (f = 1).
- **Sem verificação:** a entrega e o walk-forward do calibrador, os p-valores de bloco do PIT (`pit_uniformity`) e as cópias ao vivo do plano, que não foram conferidas de novo.
