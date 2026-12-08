# Cobertura do IC "95 %" do bootstrap em blocos em janelas curtas, H148

## Pré-registro

Escrito em 2026-11-23, **antes** de qualquer código deste estudo e de qualquer célula do protocolo abaixo. Vem do rascunho de 2026-11-18 (`docs/daily_ml/2026-11-18_rascunho_ic_bootstrap.md`, PR #37). O autor o aprovou em 2026-11-23 ("estou de acordo") com três emendas, aplicadas aqui:

1. a tabela que motiva o estudo é a refeita;
2. n_boot = 1000;
3. 23 dias na grade de n.

É um estudo de método **só em simulação**: nenhum número de previsão real entra na escolha. Não muda q10, q50 nem q90 servidos, nem o calibrador. **O portão do refit não muda aqui**; isso pede um pré-registro próprio depois. O sha256 é o de `algo_gate.prereg_sha` sobre este documento: da linha de título "Pré-registro" até a linha anterior ao título da seção de resultado.

### O IC em questão

`models.d1.block_bootstrap_skill` (`src/models/d1.py`): a skill de RMSE `1 − RMSE(pred)/RMSE(ref)` com IC 95 % por blocos móveis de 7 dias, percentil, largura `max(1, min(7, n_dias // 2))`.

Onde é publicado ou decide, e a janela de cada lugar:

- **o site:** o "Ganho em relação ao dia anterior" e a faixa móvel, em 30 e 90 dias (`src/evaluation/prospective.py`, `windows=(30, 90)`);
- **os placares:** o das sombras (`scripts/shadow.py`, de 20 a 60 dias por sombra) e o da noite (`scripts/night_scoreboard.py`, 23 dias, parada);
- **os relatórios:** o mensal e o da manhã das usinas (cerca de 30 dias);
- **o artigo:** janelas retrospectivas de centenas de dias.

O par `evaluation.promotion` (o portão do refit, `WINDOW_DAYS = 90`, `MIN_EVAL_DAYS = 14`, `BLOCK_DAYS = 7`) usa o mesmo sorteio sobre uma razão de somas. Ele é medido aqui só como descrição (abaixo) e não muda.

### O que já foi visto (antes deste texto)

Os números já vistos vêm todos do mesmo processo de referência: y = 0; erro do modelo 0,8·z; erro da referência z + N(0; 0,5²); z = 2·f_dia + N(0; 1) por hora, com f_dia ~ N(0; 1) independente entre dias; 24 horas por dia; skill populacional 1 − √(0,64·5/5,25) = 0,2193; n_boot = 400.

- **O revisor (Opus, 2026-11-18)**, com 300 réplicas, para o bloco 7, o bloco 3 e o bloco 1:
  - 14 dias: 0,547, 0,830 e 0,887;
  - 30 dias: 0,833, 0,893 e 0,920;
  - 90 dias: 0,947, 0,933 e 0,947.
  - Com fator diário AR(1), só o bloco 7: 0,573, 0,850 e 0,927 (ρ = 0,3) e 0,553, 0,780 e 0,870 (ρ = 0,7), em 14, 30 e 90 dias. Esses não foram refeitos.
- **Refeito no resumo de decisão de 2026-11-23** (um script novo com a função de produção, semente 12345, n_boot = 400). Esta é a tabela que motiva o estudo (emenda 1):

  | dias | réplicas | bloco 7 | bloco 3 | bloco 1 |
  |---|---|---|---|---|
  | 14 | 3.000 | **0,595** | 0,822 | 0,886 |
  | 23 | 1.000 | 0,785 | 0,875 | 0,907 |
  | 30 | 3.000 | **0,829** | 0,891 | 0,919 |
  | 60 | 1.000 | 0,892 | 0,920 | 0,938 |
  | 90 | 3.000 | **0,913** | 0,927 | 0,939 |
  | 285 | 1.000 | 0,948 | 0,953 | 0,946 |
  | 644 | 1.000 | 0,930 | 0,926 | 0,929 |

  A cobertura de 90 dias do rascunho (0,947 em 300 réplicas) era otimista. O erro de Monte Carlo destas linhas vai de 0,005 a 0,009.
- **O que isso já revela dos candidatos:** os blocos 3 e 1 são casos do candidato (C) abaixo só onde min(7, ⌊n/5⌋) coincide com eles, o que não acontece em nenhum n da grade. Nenhum dos candidatos (B), (D) ou (E) foi rodado.

### Pergunta

Existe, entre candidatos fixados antes, um IC que cubra ≥ 0,93 em todas as células de 30 dias ou mais e cujo tamanho do teste do portão seja ≤ 0,05, sem perder mais de 10 % de poder em 90 dias contra o método atual?

### Protocolo

- **Processos:** o de referência acima, com três variações:
  - o fator diário AR(1) com ρ ∈ {0; 0,3; 0,7}, com variância marginal 1;
  - o erro do modelo `a·z` com a ∈ {0,8; a₀; 1,2}, em que **a₀ = √(5,25/5) ≈ 1,0247** dá skill populacional 0 (o tamanho do teste) e a = 1,2 dá um modelo pior (o poder);
  - n_dias ∈ {14, 23, 30, 60, 90} (emenda 3: o 23).
- **Corrigido antes de qualquer número (2026-11-23, decisão do autor):** o rascunho dizia "a = 1,0 = sem diferença". No processo do próprio rascunho, porém, a skill populacional é 1 − a·√(5/5,25), e a = 1,0 dá +0,024, e não 0. O zero é a₀ = √(5,25/5). Nenhuma célula foi rodada com nenhum dos dois valores.
- **Réplicas e sementes:** 1.000 réplicas por célula, semente 20_261_118 (literal Python; o inteiro de 2026-11-18). n_boot = **1000** (emenda 2), o `N_BOOT` de produção.
- **Candidatos:**
  - (A) o atual: blocos móveis de 7 dias, percentil;
  - (B) o bootstrap estacionário (Politis–Romano), bloco médio de 7 dias, percentil;
  - (C) blocos móveis com largura min(7, ⌊n/5⌋), no mínimo 1, percentil;
  - (D) o IC studentizado (bootstrap-t), blocos móveis de 7 dias;
  - (E) o (A) com `MIN_EVAL_DAYS` de 30 no portão, sem mudar o IC (só muda quando o portão lê).
- **Métricas por célula:**
  - a **cobertura** do IC 95 % da skill populacional da célula;
  - o **tamanho**: em a = a₀, a fração das réplicas em que o limite inferior da piora fica acima de 0. No IC da skill, isso é o limite superior abaixo de 0;
  - o **poder**: a mesma fração em a = 1,2.
- **Critério:**
  - escolhe-se o candidato com cobertura ≥ 0,93 em todas as células de n ≥ 30 e tamanho ≤ 0,05 em todas as células;
  - o desempate é o maior poder em 90 dias, com perda de no máximo 10 % contra (A);
  - se nenhum passar, fica (A), e os ICs de janela de até 90 dias passam a ser rotulados "aproximado" onde são publicados.
- **Dado real:** nenhum na escolha. Depois da escolha, como descrição sem refazer nada, conta-se quantas decisões passadas do portão do refit teriam mudado.

### O que este estudo não faz

- Não muda q10, q50 ou q90 servidos, o calibrador, as famílias de Holm (m = 11; m = 2 da noite, parada) nem o DM-HLN das sombras.
- Não muda o portão do refit: isso pede um pré-registro próprio.
- Não refaz decisões passadas do portão nem os artefatos ativos.
- **Site:** depois da escolha e do OK do autor, só pode mudar o método ou o rótulo do IC publicado.

### Limitações declaradas antes

- **Os processos são gaussianos, com fator diário AR(1).** A cauda real dos erros e o corte não estão neles.
- **A skill de RMSE é uma razão.** O portão usa outra estatística (a razão de somas de `evaluation.promotion`), medida aqui só pelo tamanho e pelo poder.
- O critério de 0,93 é uma folga sobre o nominal de 0,95, fixada antes.

## Resultado

Ainda não rodado.
