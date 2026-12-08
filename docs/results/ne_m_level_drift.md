# O deslocamento lento de nível da combinação M na eólica do NE (H144, diagnóstico DESCRITIVO, sem portão)

## Plano (descritivo)

Escrito em 2026-11-06 e commitado **antes de qualquer número deste diagnóstico**. Pedido: resíduo 6 do juiz ML r7 (`judge-kit/ml/r7/judgment.md`, "O nível de M e de A"), via a sessão 7e.

**Isto não é um teste.** Não há hipótese nula, portão, família de Holm nem veredito, e nada aqui promove, serve ou muda qualquer receita, `config/` ou workflow. Os números servem para decidir se vale pré-registrar uma correção de nível depois. O período é o de desenvolvimento, já visto por muitos estudos, inclusive a H124, a H129 e a H136.

### De onde vem a pergunta

- A H124 (`ne_points_bias.md`) e a H136 (`ne_m_season_bias.md`) acharam o mesmo padrão:
  - a correção por célula da H60 calibra a mediana: Ah 0,641 → 0,549; Mh com KS 0,029;
  - mas o placebo de 28 dias também pega o ganho. Na H136, Mh contra Mhp dá +0,343 % [−0,127; +0,901].
- A leitura do juiz: o viés de M é um deslocamento lento de nível, que um erro de 4 semanas atrás ainda carrega. A pergunta é de que escala ele é e o que o acompanha.

### Dados (só caches locais, `NEML_NWP_OFFLINE=1`)

- **M:** a H129 pelo caminho da H136, `ne_m_season_bias.load()`, com os mesmos caches A e C9 de sha256 conferidos. O diagnóstico usa os quantis **crus** de M (os que a correção da H124/H136 desloca), antes da entrega. Os dias de emissão vão de 2024-10-01 a 2026-10-11.
- **Erro diário:** `e_D` = a média, nas 24 horas-alvo de D+1, de `y − q0.5` (MW). Um dia sem as 24 horas observadas fica fora. Também em % da capacidade SIGA do dia (`world.capacity`).
- **Candidatos a motor lento**, todos por dia de emissão:
  - a capacidade instalada da eólica do NE no ANEEL SIGA (`world.capacity`, MW) e o seu crescimento nos 90 dias anteriores;
  - o corte realizado do ONS nas horas-alvo (`standard_metrics.ne_ons("eol")`, média em MW). É informação do dia-alvo, que não existe na emissão: serve aqui só para descrever, nunca como feature;
  - o corte planejado do ONS para D (`plan_cut_state.plan_columns`, `plan_ser_dia`, o sinal da H140);
  - o mês do ano (a estação).

### O que se calcula (fixado agora; nada é escolhido pelos números)

1. **Escala de tempo:**
   - a autocorrelação de `e_D` nos lags 1..120 dias, com o pareamento das datas e os dias ausentes fora, e a banda de ruído branco ±1,96/√n;
   - o mesmo para `e_D` menos a média do seu mês do ano (todos os anos juntos), para separar a estação do resto;
   - os resumos: o primeiro lag dentro da banda, o primeiro lag com ACF < 1/e, e a ACF nos lags 7, 14, 28, 56 e 91.
2. **O que acompanha o nível:**
   - a correlação de Pearson de `e_D` com cada candidato, e também a das médias móveis de 28 dias (só passado) dos dois lados;
   - o IC de 95 % vem de bootstrap circular de blocos de 28 dias (1000 sorteios, semente 0, `ne_m_season_bias.circular_draws`). O bloco é longo porque `e_D` é autocorrelacionado;
   - o R² de MQO de `e_D` sobre: os 12 meses; o corte realizado; a capacidade; e os três juntos. Isso só descreve: não é teste e não tem p-valor.
3. **Quanto uma correção só de nível tiraria do viés, por lag:**
   - a correção é `q0.5 + média de e` dos dias de emissão D−L−2..D−L−k−1. É `shadow.hl_bias_correct` com uma célula só (`cuts = ()`, `block = 24`), λ = 0 e β = 1, deslocada L dias por `ne_points_bias.placebo_correct`;
   - a grade: k ∈ {7, 28, 60} e L ∈ {0, 7, 14, 28, 56, 91}. L = 0 é o que a emissão real já sabe;
   - **avaliação em 2025:** os dias de emissão de 2025-03-04 a 2025-12-31, onde a janela de todo (k, L) da grade está inteira dentro dos dados (que começam em 2024-10-01);
   - as medidas:
     - o viés médio (MW) antes e depois, e a fração tirada, `1 − |viés depois| / |viés antes|`;
     - a média, nos meses, de |viés do mês| antes e depois, e a fração tirada;
     - o RMSE horário do q0.5;
     - P(y ≤ q0.5);
   - **teto descritivo:** subtrair de cada mês de 2025 a sua própria média (na amostra, impossível ao vivo). É o máximo que uma correção de nível na escala do mês tiraria;
   - **2026** (de 2026-01-01 a 2026-10-11, já visto na H136) vai ao lado, também só como descrição.

### O que ficaria para um registro futuro, e o que não fica

- Se a ACF cair devagar e a fração tirada por L = 28 ficar perto da de L = 0, o deslocamento é lento. Uma correção de nível de janela longa seria então o próximo registro, com placebo e portão próprios.
- Se o corte ou a capacidade acompanharem o nível, o registro seria uma feature ou escala, não uma correção.
- Nada aqui escolhe k, L ou β para esse registro. Ele teria de fixá-los em dados que não estes, ou declarar o otimismo.

### Contagem

0 comparações de veredito e 0 contas de portão. Os 18 pares (k, L), o teto e as correlações são todos descritivos.

## Resultado

Gerado por `scripts/experiments/ne_m_level_drift.py` (números do código, nada calculado à mão). **Descritivo: sem portão e sem veredito.**

- Proveniência: HEAD `90c5e2a` (scripts/src sujos: True), sha do plano `bd6df1d8b1d2`, sha256 dos caches A `a309a245`, sha256 C9 `cf074210`, sha256 P `8e85fe19`; load [39.44, 14.9, 7.45] → [68.33, 36.25, 17.13].
- Dias com as 24 h: 730 (2024-10-01 a 2026-10-11). Erro médio de M (y − q0.5 cru): -211,0 MW (-0,66 % da capacidade SIGA).

### 1. Escala de tempo (ACF de e_D)

| série | n | banda ±1,96/√n | 1º lag na banda | 1º lag < 1/e | lag 1 | lag 7 | lag 14 | lag 28 | lag 56 | lag 91 |
|---|---|---|---|---|---|---|---|---|---|---|
| e_D | 730 | 0,073 | 9 | 2 | 0,471 | 0,153 | 0,079 | -0,092 | -0,027 | -0,028 |
| e_D − média do mês do ano | 730 | 0,073 | 6 | 2 | 0,447 | 0,119 | 0,048 | -0,130 | -0,048 | -0,045 |

Média de e_D por mês do ano (MW; dias):

| mês | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e_D | 179 (62) | -140 (56) | -23 (62) | -265 (49) | -349 (62) | -291 (60) | -542 (62) | -473 (62) | -257 (60) | -303 (73) | -195 (60) | 135 (62) |

### 2. O que acompanha o nível

Pearson r com IC de 95 % (bootstrap circular, blocos de 28 dias). O corte realizado é do dia-alvo: descreve, não é feature.

| candidato | dias | r diário [IC] | r das médias de 28 dias [IC] |
|---|---|---|---|
| `capacity_mw` | 730 | -0,023 [-0,161; 0,120] | -0,058 [-0,385; 0,245] |
| `capacity_growth_90d_mw` | 640 | 0,031 [-0,107; 0,155] | 0,070 [-0,218; 0,352] |
| `cut_realized_mw` | 730 | -0,279 [-0,399; -0,134] | -0,457 [-0,619; -0,256] |
| `plan_ser_dia` | 728 | -0,316 [-0,438; -0,153] | -0,614 [-0,746; -0,434] |

R² de MQO de e_D (descritivo, sem p-valor): mes 0,044; corte 0,078; capacidade 0,001; plano 0,100; todos 0,143.

### 3. Correção só de nível por lag

**2025** (dias de emissão 2025-03-04 a 2025-12-31). M cru: viés -274,5 MW, |viés do mês| médio 293,7 MW, RMSE 1591,2 MW, P(y ≤ q0.5) 0,556.

| k | L | viés depois (MW) | viés tirado | |viés do mês| tirado | skill RMSE | P(y ≤ q0.5) |
|---|---|---|---|---|---|---|
| 7 | 0 | -10,0 | +96,4 % | +58,8 % | -0,4 % | 0,472 |
| 7 | 7 | -31,6 | +88,5 % | +47,1 % | -3,6 % | 0,480 |
| 7 | 14 | -44,7 | +83,7 % | +20,9 % | -5,0 % | 0,487 |
| 7 | 28 | 63,8 | +76,8 % | -37,0 % | -9,0 % | 0,468 |
| 7 | 56 | 76,8 | +72,0 % | -5,2 % | -7,6 % | 0,458 |
| 7 | 91 | -33,0 | +88,0 % | +8,1 % | -6,1 % | 0,494 |
| 28 | 0 | -19,4 | +92,9 % | +49,6 % | -0,4 % | 0,475 |
| 28 | 7 | -1,0 | +99,6 % | +24,5 % | -1,8 % | 0,474 |
| 28 | 14 | 32,1 | +88,3 % | +6,1 % | -1,5 % | 0,466 |
| 28 | 28 | 90,2 | +67,1 % | -38,0 % | -1,9 % | 0,455 |
| 28 | 56 | 55,7 | +79,7 % | -17,3 % | -0,4 % | 0,465 |
| 28 | 91 | -16,8 | +93,9 % | +20,2 % | -0,3 % | 0,483 |
| 60 | 0 | 38,3 | +86,1 % | +25,1 % | +0,5 % | 0,462 |
| 60 | 7 | 48,4 | +82,4 % | +16,4 % | -0,0 % | 0,463 |
| 60 | 14 | 59,5 | +78,3 % | +2,9 % | -0,4 % | 0,460 |
| 60 | 28 | 67,8 | +75,3 % | -6,8 % | +0,8 % | 0,458 |
| 60 | 56 | 16,9 | +93,8 % | +23,7 % | +1,7 % | 0,469 |
| 60 | 91 | -25,5 | +90,7 % | -4,9 % | -0,2 % | 0,486 |
| teto: média do próprio mês (na amostra) | — | -0,0 | +100,0 % | +100,0 % | +2,8 % | 0,470 |

**2026** (dias de emissão 2026-01-01 a 2026-10-11, já visto na H136). M cru: viés -184,0 MW, |viés do mês| médio 387,0 MW, RMSE 1572,6 MW, P(y ≤ q0.5) 0,549.

| k | L | viés depois (MW) | viés tirado | |viés do mês| tirado | skill RMSE | P(y ≤ q0.5) |
|---|---|---|---|---|---|---|
| 7 | 0 | -7,1 | +96,1 % | +70,6 % | +0,5 % | 0,480 |
| 7 | 7 | 1,2 | +99,4 % | +53,6 % | -1,5 % | 0,495 |
| 7 | 14 | -3,7 | +98,0 % | +56,1 % | -1,9 % | 0,487 |
| 7 | 28 | -52,7 | +71,3 % | +51,9 % | -0,2 % | 0,501 |
| 7 | 56 | -84,5 | +54,1 % | +27,8 % | -0,5 % | 0,508 |
| 7 | 91 | -47,6 | +74,2 % | -42,1 % | -7,7 % | 0,511 |
| 28 | 0 | -8,7 | +95,3 % | +63,8 % | +1,4 % | 0,489 |
| 28 | 7 | -20,2 | +89,0 % | +63,8 % | +1,2 % | 0,492 |
| 28 | 14 | -44,1 | +76,0 % | +59,1 % | +1,0 % | 0,498 |
| 28 | 28 | -80,1 | +56,5 % | +42,4 % | +1,4 % | 0,510 |
| 28 | 56 | -74,1 | +59,7 % | +18,6 % | -0,2 % | 0,508 |
| 28 | 91 | -76,1 | +58,6 % | -31,5 % | -5,2 % | 0,524 |
| 60 | 0 | -47,3 | +74,3 % | +62,9 % | +2,2 % | 0,500 |
| 60 | 7 | -56,2 | +69,4 % | +55,1 % | +2,0 % | 0,504 |
| 60 | 14 | -64,7 | +64,8 % | +46,5 % | +2,0 % | 0,507 |
| 60 | 28 | -77,2 | +58,0 % | +30,2 % | +1,2 % | 0,511 |
| 60 | 56 | -72,5 | +60,6 % | -3,6 % | -1,8 % | 0,514 |
| 60 | 91 | -97,4 | +47,1 % | -29,7 % | -4,3 % | 0,531 |
| teto: média do próprio mês (na amostra) | — | -0,0 | +100,0 % | +100,0 % | +3,4 % | 0,485 |

### Reprodução

A mesma rodada foi repetida num worktree limpo no HEAD `90c5e2a`, com `data/` como symlink: o JSON `results` e a tabela saíram idênticos (só o load muda). O "sujos: True" das duas rodadas vem de outra coisa:
- na árvore principal, edições pendentes de outras sessões em `scripts/shadow.py`, nas funções de replay e placar. `hl_bias_correct` está intocada;
- no worktree, os `__pycache__` não rastreados, porque o `.gitignore` não foi copiado.

### Leitura (descritiva, sem veredito)

Todos os números abaixo vêm das tabelas acima.

- **A escala é curta, não longa.**
  - A ACF de `e_D` é 0,471 no lag 1, cai abaixo de 1/e no lag 2 e entra na banda no lag 9 (lag 6 sem a média do mês). No lag 28 já é negativa: −0,092 (−0,130 sem o mês).
  - O que fica é um viés médio negativo, −211,0 MW no período inteiro, e um perfil sazonal: a média por mês do ano vai de +179 MW (jan) a −542 MW (jul).
- **Por que o placebo de 28 dias pegava o ganho:**
  - qualquer janela, de qualquer lag, tira quase todo o viés médio. Em 2025 a fração tirada fica entre +67,1 % e +99,6 % nas 18 células, e P(y ≤ q0.5) passa de 0,556 para 0,455–0,494;
  - na escala do mês, o lag pesa. Com k = 7, a fração de |viés do mês| tirada é +58,8 % em L = 0, +20,9 % em L = 14 e −37,0 % em L = 28. Com k = 28 é +49,6 % em L = 0 e −38,0 % em L = 28;
  - em 2026, L = 28 ainda tira +42,4 % (k = 28) e +51,9 % (k = 7), contra +63,8 % e +70,6 % em L = 0.
- **Uma correção só de nível quase não mexe no RMSE.** A skill vai de −9,0 % a +2,2 % nas 36 células de 2025 e 2026. O teto, a média de cada mês na própria amostra, dá só +2,8 % em 2025 e +3,4 % em 2026.
- **O que acompanha o nível:**
  - a capacidade SIGA não acompanha: r −0,023 [−0,161; 0,120]; o crescimento em 90 dias dá 0,031 [−0,107; 0,155];
  - o corte acompanha, mais forte nas médias de 28 dias. Para o planejado (`plan_ser_dia`), r é −0,316 diário [−0,438; −0,153] e −0,614 nas médias [−0,746; −0,434]. Para o realizado, −0,279 diário [−0,399; −0,134] e −0,457 nas médias [−0,619; −0,256];
  - o sinal negativo quer dizer que, com mais corte, `y − q0.5` fica mais negativo, ou seja, M superestima mais;
  - R² de MQO: plano 0,100; mês 0,044; todos juntos 0,143.
- **O que isso sugere para um registro futuro.** Pelo plano, se o corte acompanha o nível, o candidato é uma feature ou escala, não uma correção de janela longa. O plano de corte do ONS já está disponível na emissão (H140). Este diagnóstico não fixa k, L nem forma nenhuma, e tudo aqui é período de desenvolvimento já visto.
