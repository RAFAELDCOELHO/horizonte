# Peso da combinação M por regime de corte planejado do ONS na eólica do NE, H140

## Pré-registro

Escrito em 2026-11-06, **antes** de qualquer código deste estudo e de qualquer número de um braço com peso por regime. Até aqui li os docs e os scripts da H129, H135, H136, H137, H81 (`plan_cut_state.md`) e H100, mais `plan_cut_state.plan_columns` e `ne_m_season_bias.circular_skill_ci`. Nenhum número do regime definido abaixo foi calculado: nem a mediana de 2025 do sinal, nem P(y ≤ q50) ou CRPS por regime. O período é o de desenvolvimento, já visto (`config/eval_protocol.toml`, `holdout.development`, `usable_for_promotion = false`). O resultado não tem poder de veredito, e nada muda em serving, sombra ou `config/`. sha256: `algo_gate.prereg_sha` sobre este documento.

### O que já foi visto, e por que este desenho é diferente

- **H129** (`ne_c9_a_blend.md`): M = 0,5 · C9 + 0,5 · A dos quantis crus, entregue pelo `ne_ifs_ens.deliver`, ganha +10,57 % [+7,82; +13,32] de A em CRPS completo em 2026. Nas horas com corte realizado, as medianas erram para lados opostos: A +739 MW, C9 −115 MW.
- **H137** (`ne_c9_a_blend_widen.md`): o ganho de M não vem de alargar a distribuição. O que resta é a mediana.
- **H135** (`ne_c9_a_blend_season.md`): um peso por grupo de meses, com os grupos de 2025, não ganhou de M: −0,19 % [−1,96; +1,24]. A regra sazonal de um ano não se repetiu no outro, e um mês caiu por herança do calibrador.
- **H136** (`ne_m_season_bias.md`): uma correção de nível sobre M perdeu para o placebo de 28 dias. Era um deslocamento lento.
- **H81 e H100:** o plano do ONS para o dia D (`programacao_x_previsao` de D) é publicado entre 17 e 21 h de D−1, então já existe na emissão das 13:00 de D. Ele carrega o regime de corte de D+1, porque o excedente energético é rateado no SIN inteiro e persiste de um dia para o seguinte.
- **A diferença:** o regime aqui não é a estação nem o erro recente. É um sinal do operador, conhecido na emissão, que muda de um dia para o outro, sobre o mecanismo que separa os vieses de A e de C9 (o corte). Nem A nem C9 leem esse plano.

### O regime (só informação disponível às 13:00 de D)

- **Sinal:** `plan_ser_dia` da eólica do NE, pelo `plan_cut_state.plan_columns` com a série de `ne_wind_points_plan.real_world()`. É a fração de corte planejado da própria série no dia D inteiro, Σ(prev − prog)⁺ / Σprev sobre os 48 patamares e os pontos eólicos do NE do mapeamento congelado. É um número por dia de emissão, igual nas 24 horas-alvo.
- **Limite:** **τ = a mediana de `plan_ser_dia` nos dias de emissão de 2025** (só o sinal, sem nenhum y). Regime **alto** se `plan_ser_dia` > τ; **baixo** se ≤ τ. Um dia sem plano válido fica no regime **sem plano** e usa o peso de M (0,5).

### Braços (as linhas, os caches e a entrega da H129; nada recalculado além disso)

- **A, C9, M:** como na H129. M = 0,5 · C9 + 0,5 · A.
- **M_w** (para escolher o peso): `w · C9 + (1 − w) · A` com o mesmo w em todas as linhas, w ∈ {0; 0,25; 0,5; 0,75; 1,0}.
- **R (o candidato):** por linha, `w_r · C9 + (1 − w_r) · A` dos quantis crus, com r o regime do dia de emissão da linha, reordenado se cruzar. Uma só entrega, como em produção: a janela do calibrador mistura dias dos dois regimes, como faria uma sombra.
- **Rp (placebo):** igual a R, mas com os **rótulos de regime dos dias embaralhados**. A permutação dos dias de emissão é única, semente 0 (`numpy.random.default_rng(0).permutation`), sobre todos os dias com plano. Mesmos w_r e a mesma proporção de dias em cada regime; perde só a ligação entre o plano e o dia.
- As horas pontuadas são as de `ne_wind_union.align` sobre P, A, C9, M, Mp (o placebo da H129, para que as linhas sejam exatamente as da H129), M_w, R e Rp.

### Os pesos (só 2025)

- Para cada regime r ∈ {alto, baixo}, w_r é o w com o menor CRPS completo de **M_w nas linhas de 2025 do regime r**. É a leitura fixada no desvio da H135: os braços de peso único, sem busca nas 25 combinações.
- Empate na 4ª casa de MW: vence o w mais perto de 0,5 (o de M); depois, o menor.
- Se w_alto = w_baixo, o regime não tem estrutura em 2025. Isso é publicado assim, e o portão não roda (R seria M).

### Portão G140 (dias de emissão de 2026-01-01 a 2026-10-11, com τ e w_r de 2025; m = 1)

Vale se, ao mesmo tempo:

1. **CRPS completo**, R contra M: ganho com IC 95 % de bloco móvel de 7 dias (`algo_gate.block_skill_ci`, 1000 sorteios, semente 0) com limite inferior **> 0**;
2. **placebo:** R contra Rp, mesma conta, limite inferior **> 0**;
3. **nenhum mês pior:** em nenhum mês **da data-alvo** de 2026, R contra M tem IC 95 % de bloco **circular** de 7 dias (`ne_m_season_bias.circular_skill_ci`) inteiro abaixo de 0 (a recomendação da H135);
4. **cobertura** do intervalo entregue de 80 % de R entre 0,78 e 0,82;
5. **integridade:** A e M reproduzem os CRPS de 2026 da H129 (942,8 e 843,2 MW, |Δ| < 0,05), e R com w_alto = w_baixo = 0,5 é M bit a bit.

Rótulos:
- vale → **candidata a sombra** (rótulo máximo; declarar é decisão do autor);
- não vale, com o limite superior do item 1 < 0 → **rejeitada**;
- o resto → **inconclusiva**.

Contas: 10 na escolha de 2025 (2 regimes × 5 pesos, sem poder de veredito) e 1 veredito.

### Descritivo (fora do portão)

- τ, a proporção de dias de cada regime em 2025 e em 2026, os CRPS de 2025 de todos os M_w por regime e o CRPS de 2026 por regime de R, M, A e C9.
- P(y ≤ q50) de R, M e A por regime e no total, em 2026.
- R contra M nas horas com e sem corte **realizado** (`standard_metrics.cut_state`: corte > 1 % da capacidade). O realizado não entra em nenhuma escolha, porque a emissão não o conhece.
- KS do PIT de R e de M em 2026.

### Fora do escopo

Outro sinal de regime (`plan_sin_dia`, `plan_ret_h`, nível previsto, corte realizado de D−1), outro limite, mais de 2 regimes, peso por hora, uma entrega separada por regime, recalcular A, C9 ou o calibrador, rede, `src/` e `config/`. Execução única: um erro de código corrigido e re-executado fica em "Desvios"; nada acima muda depois de ver um número.

## Resultado

sha256 do pré-registro (`algo_gate.prereg_sha`): `6cab9a03d1830684f1873c73b85a16180c8ee83bf783b01136c4061de205b6c2`, 2026-11-06 19:47 UTC.

**Desvio (2026-11-06, antes de qualquer número): a hora de publicação do plano só pode ser verificada em parte.** A coordenação pediu que a revisão confira, dia a dia, que o plano de D usado foi publicado antes das 13:00 de D, pela hora de publicação do arquivo e não pela data-alvo. O código lê o **consolidado histórico** (`data/raw/ons_programacao/xprev/`), que não guarda hora de publicação. O ONS regrava arquivos: na pesquisa de 2026-10-22 (`plan_cut_state.md`), cerca de 5 % dos arquivos dos últimos 60 dias foram regravados depois de começado o dia-alvo. Só as cópias ao vivo (`data/ons_forecast/<D>.csv.xz`, desde 2026-10-18, fora da janela deste estudo) guardam o `Last-Modified`. O que a revisão pode fazer, e fará:
1. ler o `Last-Modified` de todas as cópias ao vivo e reportar o mais tardio em relação às 13:00 do dia programado;
2. medir a diferença de `plan_ser_dia` entre a cópia ao vivo e o consolidado nos dias em que os dois existem.

O risco que fica, declarado aqui: em dias regravados do histórico, o consolidado pode carregar uma revisão posterior à emissão. Isso favoreceria R. A informação foi documentada na H81 e é a mesma que a sombra `plan_cut_state` leria ao vivo. Nada no desenho muda por causa disso.

Gerado por `scripts/experiments/ne_c9_a_blend_regime.py` em 2026-11-06 às 17:35 BRT, com `NEML_NWP_OFFLINE=1`, `nice -n 15` e uma thread. Levou 65 s de CPU e 2 min 30 s de parede. A carga (1, 5, 15 min) era 17,1 / 22,1 / 26,7 no início e 57,4 / 36,9 / 31,9 no fim: a máquina era compartilhada, e isto não é benchmark. HEAD `cfd7f48`: o script e todos os módulos que ele usa estão iguais aos do commit do código (`7c5008c`), e a árvore de `scripts/experiments/` estava limpa. Saída: `data/processed/ne_c9_a_blend_regime.json`, fora do git. O sha256 do bloco `results` (`json.dumps(…, sort_keys=True)`) é `37c0d3ef4bba0b5b11623790645991702cbf96a7857a4dc7d0b6ac2bad5f8c4c`.

São 15 294 horas: 365 dias de 2025 e 278 no portão. São as linhas da H129, as mesmas antes e depois de entrarem R e Rp.

### Regime e pesos (2025)

- **τ = 0,0480**: a mediana de 2025 de `plan_ser_dia`, corte planejado de 4,8 % do previsto no dia.
- **Dias por regime:** em 2025, alto 49,6 %, baixo 49,9 % e sem plano 0,5 % (2 dias); em 2026, alto 46,3 % e baixo 53,7 %.

| regime | w = 0 | 0,25 | 0,5 | 0,75 | 1,0 | w_r |
|---|---|---|---|---|---|---|
| alto (CRPS de M_w em 2025, MW) | 1098,6 | 989,5 | 920,4 | **896,4** | 925,4 | **0,75** |
| baixo | 970,3 | 912,1 | **895,0** | 921,0 | 983,4 | **0,5** |

Em 2025 havia estrutura: nos dias de corte planejado alto, o C9 merecia mais peso, como o mecanismo previa (A erra para cima no corte).

### Portão G140 (2026-01-01..2026-10-11)

| item | número | vale? |
|---|---|---|
| 1. CRPS completo, R contra M, IC > 0 | −1,23 % [−2,66; −0,04] (853,6 contra 843,2 MW) | não vale |
| 2. R contra o placebo Rp, IC > 0 | −0,93 % [−2,41; +0,31] (Rp 845,7 MW) | não vale |
| 3. nenhum mês da data-alvo pior (bloco circular) | junho −3,53 % [−5,87; −1,06] e setembro −5,01 % [−6,40; −3,58] inteiros abaixo de 0 | não vale |
| 4. cobertura de 80 % de R em [0,78; 0,82] | 0,806 | vale |
| 5. integridade | A 942,82 e M 843,18 MW (os da H129); R com 0,5/0,5 = M bit a bit | vale |

**G140 não vale, e o limite superior do item 1 fica abaixo de 0: a H140 é rejeitada.**

### Descritivo (fora do portão)

| 2026 | CRPS de A | C9 | M | R | P(y ≤ q50) A | M | R |
|---|---|---|---|---|---|---|---|
| regime alto (130 dias) | 944,7 | 929,8 | **839,6** | 861,4 | 0,729 | 0,603 | 0,517 |
| regime baixo (148 dias) | 941,2 | 901,4 | 846,4 | 846,6 | 0,559 | 0,498 | 0,498 |
| total | 942,8 | 914,8 | **843,2** | 853,6 | 0,639 | 0,548 | 0,507 |

- **O que R corrige e o que não corrige.** R tira o viés da mediana justamente nos dias de corte planejado alto (0,603 → 0,517) e melhora o PIT: KS 0,022 contra 0,049 de M. Mas o CRPS piora: nos dias de regime alto, R tem 861,4 MW contra 839,6 de M. A mediana fica mais calibrada e a distribuição erra mais.
- **R contra M pelo corte realizado** (o realizado não entra em escolha nenhuma): com corte −1,47 % [−3,34; +0,23]; sem corte −0,79 % [−1,83; +0,12].
- **R contra A:** +9,46 % [+5,72; +12,78].
- **R contra M, mês a mês (data-alvo, bloco circular), em %:**

| jan | fev | mar | abr | mai | jun | jul | ago | set | out |
|---|---|---|---|---|---|---|---|---|---|
| −0,30 | −0,21 | +0,07 | −1,90 | −0,85 | **−3,53** | −3,88 | +2,64 | **−5,01** | +2,26 |

### Leitura (descritiva, não é veredito)

O plano do ONS separa os dias da forma que o mecanismo previa. Em 2025, nos dias de corte planejado alto, o melhor peso do C9 foi 0,75, e nos baixos continuou 0,5. Em 2026, porém, esse peso a mais **piora** o CRPS dos dias de regime alto, apesar de levar a mediana para perto de 0,5. O placebo, com os mesmos pesos em dias sorteados, fica até melhor que R (845,7 contra 853,6 MW). Isso indica que o peso de 0,75 escolhido em 2025 não carrega a informação do plano para 2026. É a mesma lição da H135: uma escolha feita num ano só não se repete no seguinte. O ganho de calibração da mediana (P 0,507, KS 0,022) não vem acompanhado de ganho de CRPS, então não basta para uma sombra.

## Revisão (Opus, 2026-11-06)

Revisão independente, por caminho próprio. A revisão reaproveitou só a carga (`real_world`, os caches, `qr_raw`, `h129.lagged`) e `ens.deliver`. Recalculou: `plan_ser_dia` a partir dos CSV crus, τ, rótulos, permutação do placebo, misturas, alinhamento, CRPS, os dois bootstraps, cobertura, P(y ≤ q50) e KS. Execução única: 51,5 s de CPU e 55,8 s de parede, uma thread, `nice -n 15`, offline. Carga 5,2 / 3,8 / 3,5 no início e 11,2 / 5,6 / 4,2 no fim. O script e os módulos que ele usa estão iguais aos de `7c5008c`.

- **Todos os números reproduzem** na precisão publicada: τ 0,047974; as duas grades de 2025; CRPS de 2026 (A 942,82, C9 914,78, M 843,18, R 853,58, Rp 845,69); R×M −1,234 % [−2,664; −0,037]; R×Rp −0,934 % [−2,409; +0,315]; os 10 meses; cobertura 0,8059; P(y ≤ q50) 0,5072 / 0,5476 / 0,6390; KS 0,0223 / 0,0490; e as tabelas por regime e por corte realizado. Conferem também o sha do pré-registro e o do bloco `results`.
- **Código × pré-registro:**
  - τ e w vêm só de 2025;
  - a escolha de w roda antes de R;
  - o placebo usa a semente 0;
  - os dias sem plano ficam com 0,5;
  - o desempate e o rótulo seguem o texto;
  - `plan_cut_state.read_plan` lê o arquivo do próprio D e exige `dat_programacao` = D, com a data-alvo em D+1.

  Não há vazamento temporal nem bug de lógica.
- **"Rejeitada" passa por pouco.** O limite superior do item 1 é −0,037 %, a 0,04 p.p. de "inconclusiva". Qualquer que fosse o rótulo, o G140 não valeria: os itens 1, 2 e 3 falham.
- **Hora de publicação (cópias ao vivo, 2026-10-18..11-06, 20 arquivos).**
  - Todos os `last_modified` caem em D−1, entre 17:55 e 21:03 BRT.
  - Nenhum passa das 13:00 de D. O mais tardio em relação a D é o plano de 2026-10-31, publicado em 10-30 às 21:03:25 BRT, 15,9 h antes da emissão.
  - A cópia de 10-18 foi baixada às 15:02 BRT de D, mas o seu `last_modified` (10-17 19:18) mostra conteúdo anterior à emissão.
  - **Paridade:** só 2026-10-18 existe nas duas fontes, porque o consolidado termina nesse dia. `plan_ser_dia` = 0,168373 pelos dois caminhos, idêntico até a 10ª casa (Δ = 0).
- **O que fica sem prova.** Os dias do estudo (2025-01..2026-10-11) não têm cópia ao vivo. A pontualidade de hoje (20 de 20, com ≥ 15,9 h de folga) e a paridade de um dia não provam nada sobre eles. O risco de revisão posterior no consolidado (~5 % de regravações, H81) continua sem medida. Ele favoreceria R, e R perdeu, então não muda o veredito.
- **Redação (nenhum número muda):**
  - "em 2026, alto 46,3 % e baixo 53,7 %" conta os 281 dias de 2026 com rótulo; nos 278 dias do portão são 130 / 148 (46,8 % / 53,2 %).
  - O conjunto embaralhado do placebo inclui 2024-10-01..12-31, porque o consolidado começa em 2024-10-01. Cabe em "todos os dias com plano" e não é vazamento, mas a proporção de regimes só se mantém no conjunto inteiro, não exatamente em 2026.
  - `pytest tests/experiments/test_ne_c9_a_blend_regime.py`: 16 passed, 0 failed, 0 skipped. O exit 1 vem só do portão global de cobertura de 80 % ao rodar um arquivo sozinho; com `--no-cov`, o exit é 0.
