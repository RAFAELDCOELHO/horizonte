# Conformal com escala por nível de geração e grupo Mondrian de rampa

Registrado em 2026-10-17, **antes de qualquer execução** das variantes (o commit deste
arquivo precede o do código e o do resultado). Protocolo de medição:
`config/eval_protocol.toml` v2 (sha256
`54ee566745ae87751573f52fc7798f6f3b58395a0923c50f89719a94ef736697`).

## Pré-registro

### Motivação (medições já feitas, em período já visto)

O conformal de produção (`MondrianMedian`: 60 resíduos por hora-alvo, ACI com γ = 0,005)
usa a mesma escala de resíduo em qualquer nível de geração e em qualquer regime. Em
2025-01-01 a 2026-10-12:

* a cobertura do entregue por quintil de nível (q50) vai de 0,745 a 0,879;
* nas horas de rampa cai: Cacimbas 0,674 contra 0,822 nas demais, Malhadinha 0,710
  contra 0,821, NE eólica 0,776 contra 0,805;
* por mês, o pior caso é 0,642 (NE eólica, nov/2025).

Um teste exploratório anterior (fora deste pré-registro, mesmo período) dividiu o
score por √(l(1−l)) + 0,15, com l = q50/escala, e obteve Winkler (α = 0,2) −1,4 % na
NE eólica e −0,74 % em Cacimbas. Dividir pelo spread q10–q90 piorou a NE e foi
rejeitado. **Esses números já são conhecidos de quem escreve este arquivo**: a forma
da escala não nasceu aqui, e o que se pré-registra é que ela não será ajustada de novo.

### Variantes

Ambas são opcionais, uma subclasse de `MondrianMedian` em `src/models/d1.py`
(`HeteroscedasticMedian`); a produção (`CALIBRATOR`, `make_calibrator`) não muda.

* **(base)** o calibrador de produção de cada série, inalterado: `mondrian_median_aci_sunrise`
  na solar, `mondrian_median_aci` na eólica.
* **(a) escala por nível.** O resíduo é dividido por
  `s(l) = √(l(1−l)) + 0,15`, com `l = clip(q50 / C, 0, 1)`, e o offset é multiplicado
  de volta por `s(l)` da linha emitida (a escala volta ao nível original, em MW).
  `C` é a capacidade disponível na emissão: a coluna `scale` do cache (pico móvel de
  365 dias até o corte de observação) nas séries NE e `capacity_mw` de
  `config/plants.toml` nas usinas. Na solar, as horas 5 e 6 mantêm o divisor de
  produção (spread q10–q90, normalização do nascer do sol) em vez de `s(l)`; os
  fatores não se empilham.
* **(b) (a) mais grupo Mondrian de rampa.** Para cada linha, `Δ = |q50(h) − q50(h−3)|`,
  com os dois q50 da MESMA emissão (usa só o previsto; as horas 0–2 não têm Δ e nunca
  são rampa). Cada janela de hora guarda, junto de cada resíduo, o Δ da linha. Uma linha
  é "rampa" se `Δ > 0` e `Δ ≥` o tercil superior (quantil 2/3) dos Δ da janela da sua
  hora, só com alvos já observados na emissão. O offset sai dos resíduos da janela que
  pertencem ao mesmo grupo (rampa ou não) da linha; se o grupo tem menos de 10
  resíduos (o menor n em que os dois ranks de α = 0,2 são finitos), usa a janela inteira
  da hora. O ACI continua por hora.

Constantes fixadas a priori, sem ajuste no teste: piso 0,15, quantil 2/3, mínimo de 10,
janela 60, γ = 0,005, α = 0,2.

### Dados e medição

* Período: emissões de 2025-01-01 a 2026-10-12 (desenvolvimento, **já visto**), com o
  aquecimento do calibrador de `eval_report.py`. O holdout prospectivo não é tocado.
* Séries: NE solar, NE eólica, Cacimbas, Malhadinha (`eval_protocol.toml`, `series.ids`).
* Preditos walk-forward em cache; calibração dia a dia via `conformalize`, só com alvos
  observados na emissão.
* Linhas pontuadas: as de `eval_report.eligible` (y observado, quantis densos finitos,
  solar só com `clearsky_ghi > 0`), na interseção da base e das duas variantes, para que
  os três sejam comparados nas mesmas linhas.
* **Métricas primárias**: (i) Winkler de α = 0,2 do intervalo entregue
  `(hi−lo) + (2/α)(lo−y)⁺ + (2/α)(y−hi)⁺`; (ii) CRPS completo (99 níveis) da grade
  alinhada ao entregue (`dense_walk_forward`/`aligned_quantiles`; a grade da variante é
  construída com a janela do grupo usado em cada linha e o mesmo alinhamento).
* Mudança relatada como % da média da base. IC 95 %: bootstrap de blocos móveis de 7
  dias sobre a diferença média diária (variante − base), 2000 reamostragens, semente 0.
* Teste: DM-HLN diário (lag 6, h = 1, como o protocolo) sobre a diferença diária de
  Winkler. **Holm** sobre a família de 8 testes (4 séries × 2 variantes); o CRPS tem a
  sua família de 8 própria, secundária.
* Diagnósticos descritivos, sem critério: cobertura por mês, largura média, cobertura
  da base e das variantes por quintil de nível (quintis de q50 entre as linhas
  pontuadas) e em horas de rampa (decil superior de |Δy| em 3 h, `ramp_mask`, como o
  protocolo).

### Critérios de aceitação

Aplicam-se a **cada** uma das três séries eólicas (NE eólica, Cacimbas, Malhadinha), onde
o defeito foi medido. Uma variante é "aceita" se, em todas elas:

1. Winkler: mudança ≤ −1 % e IC de blocos de 7 dias exclui 0 e p de Holm < 0,05;
2. CRPS completo alinhado: mudança pontual ≤ 0;
3. cobertura de 80 % por quintil de nível dentro de 0,80 ± 0,04 (os cinco quintis em
   [0,76; 0,84]);
4. cobertura nas horas de rampa ≥ 0,77;

**e** a solar (NE solar) não piora: mudança pontual ≤ 0 tanto no Winkler quanto no CRPS,
e o limite superior do IC do Winkler não passa de +1 %. A cobertura da solar é relatada,
não é critério.

### Veredito e recomendação (regra fixada agora)

* **candidata a sombra**: aceita pelos critérios acima nas quatro séries.
* **rejeitada**: em qualquer série, Winkler ou CRPS piora com o IC todo acima de 0; ou a
  solar piora (definição acima); ou a NE eólica não tem ganho pontual de Winkler (≥ 0).
* **inconclusiva**: qualquer outro caso (por exemplo, ganho real mas abaixo de −1 % em
  uma usina, ou uma cobertura condicional fora da faixa).

O período é de desenvolvimento: nenhum resultado aqui promove nada. "Candidata a sombra"
significa só entrar na sombra prospectiva; a promoção segue `config/eval_protocol.toml`
(`promotion`: ≥ 90 dias prospectivos, DM-HLN + Holm sobre o CRPS completo).

## Resultado

Gerado por `scripts/experiments/conformal_level.py` em 2026-10-17. Período de desenvolvimento (2025-01-01 a 2026-10-12), **já visto**: evidência, não promoção. Variação = variante − base, em % da média da base (negativo = melhor). IC 95 %: blocos de 7 dias, 2000 reamostragens. p de Holm: família de 8 (4 séries × 2 variantes).

### Winkler (α = 0,2) e CRPS completo alinhado

| série | variante | dias | Winkler base | Winkler Δ % [IC 95 %] | p Holm | CRPS base | CRPS Δ % [IC 95 %] | p Holm (CRPS) |
|---|---|---|---|---|---|---|---|---|
| NE solar | (a) | 646 | 3126.67 MW | -0.07 [-0.51; +0.44] | 1.000 | 495.02 MW | -0.14 [-0.30; +0.02] | 0.223 |
| NE solar | (b) | 646 | 3126.67 MW | +3.35 [+2.41; +4.28] | 0.000 | 495.02 MW | +1.33 [+0.93; +1.71] | 0.000 |
| NE eólica | (a) | 646 | 7020.61 MW | -1.43 [-2.00; -0.97] | 0.000 | 1121.70 MW | -0.50 [-0.68; -0.35] | 0.000 |
| NE eólica | (b) | 646 | 7020.61 MW | +0.02 [-0.90; +0.83] | 1.000 | 1121.70 MW | +0.28 [-0.04; +0.58] | 0.223 |
| Cacimbas | (a) | 647 | 59.08 MW | -0.74 [-1.14; -0.29] | 0.004 | 9.69 MW | -0.32 [-0.48; -0.17] | 0.000 |
| Cacimbas | (b) | 647 | 59.08 MW | +0.86 [+0.22; +1.54] | 0.045 | 9.69 MW | +0.46 [+0.19; +0.74] | 0.005 |
| Malhadinha | (a) | 647 | 16.17 MW | -1.20 [-1.67; -0.70] | 0.000 | 2.66 MW | -0.55 [-0.71; -0.37] | 0.000 |
| Malhadinha | (b) | 647 | 16.17 MW | +0.01 [-0.75; +0.87] | 1.000 | 2.66 MW | +0.13 [-0.15; +0.44] | 0.385 |

### Cobertura do intervalo de 80 %

| série | calibrador | geral | Q1 | Q2 | Q3 | Q4 | Q5 | rampa | demais | pior mês | largura (MW) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| NE solar | base | 0.800 | 0.807 | 0.805 | 0.776 | 0.790 | 0.820 | 0.759 | 0.803 | 0.720 | 2244.2 |
| NE solar | (a) | 0.800 | 0.807 | 0.809 | 0.794 | 0.797 | 0.793 | 0.762 | 0.802 | 0.720 | 2248.3 |
| NE solar | (b) | 0.800 | 0.797 | 0.802 | 0.792 | 0.802 | 0.806 | 0.778 | 0.800 | 0.723 | 2354.6 |
| NE eólica | base | 0.803 | 0.821 | 0.757 | 0.777 | 0.830 | 0.828 | 0.766 | 0.806 | 0.642 | 5032.3 |
| NE eólica | (a) | 0.801 | 0.808 | 0.769 | 0.792 | 0.829 | 0.806 | 0.768 | 0.805 | 0.668 | 4996.5 |
| NE eólica | (b) | 0.802 | 0.812 | 0.778 | 0.794 | 0.826 | 0.800 | 0.771 | 0.806 | 0.694 | 5095.5 |
| Cacimbas | base | 0.803 | 0.877 | 0.800 | 0.753 | 0.755 | 0.831 | 0.679 | 0.817 | 0.686 | 44.0 |
| Cacimbas | (a) | 0.803 | 0.857 | 0.798 | 0.762 | 0.775 | 0.826 | 0.682 | 0.817 | 0.693 | 43.5 |
| Cacimbas | (b) | 0.805 | 0.855 | 0.795 | 0.770 | 0.779 | 0.824 | 0.672 | 0.819 | 0.708 | 44.4 |
| Malhadinha | base | 0.807 | 0.879 | 0.816 | 0.745 | 0.752 | 0.843 | 0.702 | 0.817 | 0.642 | 11.7 |
| Malhadinha | (a) | 0.806 | 0.860 | 0.809 | 0.755 | 0.766 | 0.842 | 0.707 | 0.817 | 0.646 | 11.7 |
| Malhadinha | (b) | 0.807 | 0.850 | 0.813 | 0.758 | 0.777 | 0.839 | 0.707 | 0.818 | 0.665 | 11.8 |

### Veredito contra o pré-registro

* **(a): inconclusiva.**
  * não atende: NE eólica: cobertura em rampa 0.768 < 0,77
  * não atende: Cacimbas: Winkler -0.74 % [-1.14; -0.29], p Holm 0.004
  * não atende: Cacimbas: quintil fora de 0,80 ± 0,04 (mín 0.762, máx 0.857)
  * não atende: Cacimbas: cobertura em rampa 0.682 < 0,77
  * não atende: Malhadinha: quintil fora de 0,80 ± 0,04 (mín 0.755, máx 0.860)
  * não atende: Malhadinha: cobertura em rampa 0.707 < 0,77
* **(b): rejeitada.**
  * não atende: NE eólica: Winkler +0.02 % [-0.90; +0.83], p Holm 1.000
  * não atende: NE eólica: CRPS +0.28 % (> 0)
  * não atende: Cacimbas: Winkler +0.86 % [+0.22; +1.54], p Holm 0.045
  * não atende: Cacimbas: CRPS +0.46 % (> 0)
  * não atende: Cacimbas: quintil fora de 0,80 ± 0,04 (mín 0.770, máx 0.855)
  * não atende: Cacimbas: cobertura em rampa 0.672 < 0,77
  * não atende: Malhadinha: Winkler +0.01 % [-0.75; +0.87], p Holm 1.000
  * não atende: Malhadinha: CRPS +0.13 % (> 0)
  * não atende: Malhadinha: quintil fora de 0,80 ± 0,04 (mín 0.758, máx 0.850)
  * não atende: Malhadinha: cobertura em rampa 0.707 < 0,77
  * não atende: NE solar: piora com IC todo acima de 0
  * não atende: Cacimbas: piora com IC todo acima de 0
  * não atende: NE solar piora
  * não atende: NE eólica sem ganho pontual de Winkler

Controle: o calibrador `HeteroscedasticMedian` sem opções reproduz o de produção bit a bit em todas as séries: NE solar sim, NE eólica sim, Cacimbas sim, Malhadinha sim.

### Leitura

* **(a) escala por nível: inconclusiva.** É o único com ganho: Winkler −1,43 % (NE
  eólica), −0,74 % (Cacimbas), −1,20 % (Malhadinha), os três com IC de blocos excluindo 0
  e p de Holm < 0,05; CRPS completo melhora nas três eólicas (−0,32 % a −0,55 %) e a solar
  fica neutra (Winkler −0,07 %, limite superior +0,44 %; CRPS −0,14 %). Falha por: Cacimbas
  abaixo do limiar de −1 % (−0,74 %); cobertura por quintil fora da faixa em Cacimbas
  (Q1 0,857) e Malhadinha (Q1 0,860); cobertura em rampa abaixo de 0,77 em NE eólica
  (0,768), Cacimbas (0,682) e Malhadinha (0,707). A escala por nível achata a cobertura
  por quintil (NE eólica 0,757–0,830 para 0,769–0,829; Cacimbas 0,753–0,877 para
  0,762–0,857), mas não toca o problema de rampa.
* **(b) (a) mais grupo de rampa: rejeitada.** O grupo definido pelo |Δ| previsto em 3 h não
  recupera a cobertura nas horas de rampa observadas (Cacimbas 0,672, pior que a base 0,679;
  Malhadinha 0,707 contra 0,702) e piora as métricas: Winkler +0,86 % em Cacimbas (IC
  +0,22; +1,54) e +3,35 % na NE solar (IC +2,41; +4,28), CRPS +1,33 % na solar. A rampa
  prevista não identifica a rampa que falha; o erro de rampa é de tempo, não de magnitude
  prevista.
* Por regra fixada, (a) é "inconclusiva", não "candidata a sombra". A decisão de pôr (a) na
  sombra prospectiva mesmo assim (ganho consistente nas três eólicas, solar neutra, custo
  de largura ≤ 0 nas eólicas) é do orquestrador: este resultado é de desenvolvimento e não
  promove nada.
* Limites: período já visto; a cobertura em rampa da base aqui (0,679 / 0,702 / 0,766) difere
  um pouco da medição anterior (0,674 / 0,710 / 0,776), provavelmente por conjunto de
  linhas, e não foi reconciliada; a forma da escala veio de um teste exploratório anterior no
  mesmo período; `scale` (pico móvel de 365 dias) precisa existir nas linhas de produção para
  o NE se a variante for à sombra.

## Desvio do pré-registro

Acrescentado em 2026-10-17, depois do resultado. As seções "Pré-registro" e "Resultado"
acima não foram alteradas.

* **O que desviou.** A regra fixada acima diz que só "candidata a sombra" entra na sombra
  prospectiva, e o veredito de (a) foi "inconclusiva" (cobertura por quintil e em rampa
  fora da faixa, ganho de Winkler da Cacimbas abaixo de −1 %). Mesmo assim, (a) foi para
  a sombra como `ne_level` (`config/shadow.toml`, início 2026-10-17; commit `18bf91a`,
  emissão travada junto com a produção).
* **Quem decidiu.** O orquestrador (Tier 1), por decisão própria; a regra de veredito não
  foi reescrita, e (a) segue registrada como "inconclusiva".
* **Por quê.** O ganho de (a) é consistente nas três eólicas (Winkler −1,43 %, −0,74 %,
  −1,20 %, ICs excluindo 0; CRPS −0,50 %, −0,32 %, −0,55 %), a solar fica neutra (Winkler
  −0,07 %, CRPS −0,14 %), e a largura não cresce nas eólicas. A sombra não muda nada
  servido (nunca é lida pelo site, pelo resumo nem pelo placar público) e o placar
  prospectivo é o único teste válido: o período de desenvolvimento já foi visto e não
  promove (`config/eval_protocol.toml`, `holdout.development`). Esperar mais evidência
  em período visto não acrescentaria informação.
* **O que a sombra não replica do pré-registro.** (i) Escopo: `ne_level` é emitida só para
  as séries NE (`scope = "ne"`); Cacimbas e Malhadinha, onde estava parte do ganho, não
  entram. (ii) Métrica e teste: o placar julga o CRPS completo alinhado (DM-HLN, Holm sobre
  as comparações declaradas do placar), não o Winkler e a família de 8 deste documento.
  (iii) Os critérios de cobertura por quintil e em rampa deste documento não são
  reavaliados na sombra; o placar relata a cobertura, sem critério.
* **O que decide no fim.** Só o placar prospectivo (`scripts/shadow.py scoreboard`, saída em
  `docs/results/shadow_scoreboard.md`): dias de emissão desde 2026-10-13 gravados antes da
  primeira hora-alvo, n ≥ 90 dias, DM-HLN sobre o CRPS completo com Holm (`promotion` em
  `config/eval_protocol.toml`). Ganho significativo e diferença média negativa em uma série
  promove; qualquer outro resultado deixa a produção como está, e (a) fica registrada como
  hipótese testada sem sucesso. Nada deste documento conta como evidência de promoção.
* **Contabilidade.** A ida à sombra não é uma comparação nova no período de desenvolvimento,
  mas o placar prospectivo passa a pagar o Holm dela. Ver `docs/results/hypothesis_ledger.md`.
