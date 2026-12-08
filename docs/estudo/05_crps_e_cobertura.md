# Sessão 5: CRPS e a cobertura da faixa de 80 %

> Referências de código: `main` em `741103bc`. As linhas andam com o tempo; se uma não bater, procure pelo nome entre parênteses.

**Você vai entender:** como se dá nota a uma previsão que é uma faixa, e não um número, e como contar se a faixa de 80 % acerta 80 % das vezes. **Antes:** sessão 4.

## 1. A ideia em uma frase

Uma previsão probabilística (que diz "entre q10 e q90, com q50 no meio") precisa de duas notas: o **CRPS**, que mede o quanto a distribuição prevista fica longe do que de fato aconteceu, e a **cobertura**, que conta quantas vezes o real caiu dentro da faixa.

## 2. Onde isso mora no código

- `src/evaluation/probabilistic.py:49` (`crps_quantile`): CRPS "central", feito só com os níveis que o modelo entrega (0,1 / 0,5 / 0,9).
- `src/evaluation/probabilistic.py:390` (`crps_dense_per_obs`): CRPS "completo", com 99 níveis e as pontas em 0 e 1.
- `src/evaluation/probabilistic.py:92` (`coverage_rate`): fração das horas em que o real ficou entre q10 e q90 (as bordas contam como dentro).
- `src/evaluation/probabilistic.py:136` (`interval_width`): largura média da faixa (quanto menor, mais "afiada").
- `src/evaluation/prospective.py:215` (`_probabilistic`): o que o placar ao vivo chama para calcular CRPS, cobertura e largura.
- `data/forecasts/scoreboard.csv`: o placar servido, uma linha por série (`eol`, `sol`).

## 3. A intuição

**Por que não basta o erro da mediana?** Duas previsões podem ter a mesma q50 e faixas muito diferentes. Uma faixa que diz "entre 10 e 12 MW" e outra que diz "entre 0 e 40 MW" têm o mesmo **MAE** (erro absoluto médio: a média de |real − q50|). O MAE não consegue dizer qual das duas descreve melhor a incerteza; o CRPS consegue.

**CRPS (Continuous Ranked Probability Score):** compara duas curvas **acumuladas** (para cada valor de MW, a chance de a geração ficar abaixo dele). A do real é um degrau: zero antes do valor que aconteceu, um depois. A da previsão sobe aos poucos, de 0 a 1. Em cada ponto do eixo dos MW, tome a distância vertical entre as duas curvas e eleve ao quadrado; o CRPS é a área embaixo desses quadrados, somada ao longo de todo o eixo. Quanto menor, melhor. O quadrado importa: a área simples entre as curvas daria a melhor nota a quem trocasse a faixa por um número só (a mediana), e o CRPS não deixa.

**Ligação com o pinball (sessão 3).** O pinball de um nível τ pune a previsão de quantil q quando o real fica do lado errado. O CRPS é o pinball médio sobre todos os níveis, vezes 2: `CRPS = 2 × (média do pinball sobre τ entre 0 e 1)` (Gneiting e Raftery, 2007). Na prática o projeto aproxima a média por trapézios (a sessão 3 deu o pinball; aqui só somamos).

**Central versus completo.** O projeto usa dois CRPS e eles não se comparam:

- **CRPS central:** só integra entre o menor e o maior nível entregue (0,1 a 0,9), com trapézios entre apenas três pontos. Ignora as **caudas** (os níveis abaixo de 0,1 e acima de 0,9) e mede o meio de forma grosseira. É o que o placar usa (`TAUS = (0.1, 0.5, 0.9)`).
- **CRPS completo:** integra de 0 a 1 com 99 níveis. É o que as comparações das sombras e o relatório de avaliação calculam (`scripts/shadow.py:3005` (`crps_dense_per_obs`) e `scripts/eval_report.py:364` (`crps_dense_per_obs`)). A promoção do refit, ao contrário, usa o central (`src/evaluation/promotion.py:19` (`crps_quantile`)).

Para uma normal padrão (a curva em sino com média 0 e desvio 1), o docstring de `crps_quantile` mostra o tamanho da diferença (`src/evaluation/probabilistic.py:61-62` (`0.460`)): 0,460 (central) contra 0,564 (completo). A maior parte não vem das caudas: com uma grade densa entre 0,1 e 0,9 a nota já sobe para 0,525. As caudas explicam 0,564 − 0,525 = 0,039; os três pontos grosseiros, 0,525 − 0,460 = 0,065.

**Cobertura.** Uma faixa q10–q90 promete que o real cai dentro em 80 % das horas. Conte os acertos e divida pelo total. Abaixo de 0,80, a faixa erra demais: ou é estreita demais (o modelo está confiante demais) ou está deslocada para um lado; contar quantas vezes o real ficou abaixo do q10 e quantas acima do q90 separa os dois casos. Acima de 0,80, é larga demais (segura, mas pouco útil).

**Largura e cobertura andam juntas.** Qualquer faixa chega a 100 % de cobertura se for larga o bastante. Por isso se olha as duas: a melhor faixa é a **mais estreita que ainda cobre 80 %**.

**PIT (Probability Integral Transform), só de relance:** para cada real, o PIT diz em que ponto da curva prevista ele caiu (um número de 0 a 1). Se a previsão é calibrada, os PITs se espalham de modo uniforme. O projeto o calcula em `src/evaluation/probabilistic.py:424` (`pit_values`), mas esta sessão fica com a cobertura.

## 4. Exemplo resolvido à mão

Números de brinquedo. **Parte A: CRPS central de uma hora.** O real é y = 5. A previsão: q10 = 2, q50 = 4, q90 = 8.

1. Nível 0,1: o real está acima de q10, então o pinball vale (5 − 2) × 0,1 = 0,30.
2. Nível 0,5: o real está acima de q50: (5 − 4) × 0,5 = 0,50.
3. Nível 0,9: o real está abaixo de q90: (8 − 5) × (1 − 0,9) = 0,30.
4. Trapézios entre os níveis (cada intervalo tem largura 0,4): 0,4 × (0,30 + 0,50) / 2 = 0,16 e 0,4 × (0,50 + 0,30) / 2 = 0,16. Soma: 0,32.
5. Vezes 2: CRPS central = **0,64**.

**Parte B: CRPS completo de uma previsão de um número só.** Se a previsão é "4" em todos os níveis e o real é 5, o pinball em cada τ é τ × 1 (o real está sempre acima). A média sobre τ de 0 a 1 é 0,5, vezes 2 dá **1,0**, que é o erro absoluto |5 − 4|. No CRPS completo, uma previsão sem faixa tira o próprio erro absoluto (na média, o MAE). No CRPS central do placar ela tira 0,8 × o erro absoluto, porque a integral só cobre de 0,1 a 0,9: os pinballs são 0,1, 0,5 e 0,9, os trapézios dão 0,12 + 0,28 = 0,40 e, vezes 2, **0,8** (`docs/results/operational_d1.md:12-13`).

**Parte C: cobertura de cinco horas.**

| hora | real | q10 | q90 | dentro? |
|---|---|---|---|---|
| 1 | 5 | 2 | 8 | sim |
| 2 | 9 | 3 | 8 | não (acima) |
| 3 | 4 | 4 | 7 | sim (na borda) |
| 4 | 1 | 2 | 6 | não (abaixo) |
| 5 | 6 | 1 | 9 | sim |

1. Acertos: 3 de 5. Cobertura = **0,6**, abaixo de 0,80: a faixa de brinquedo é estreita.
2. Larguras: 6, 5, 3, 4, 8. Largura média = 26 / 5 = **5,2**.

## 5. Confira com o código do projeto

```python
import numpy as np
from evaluation.probabilistic import (
    coverage_rate, crps_dense, crps_quantile, interval_width, pinball_by_level)

y = np.array([5.0])
assert abs(crps_quantile(y, np.array([[2.0, 4.0, 8.0]]), [0.1, 0.5, 0.9]) - 0.64) < 1e-12
point = np.full((1, 99), 4.0)  # "4" em todos os 99 níveis
assert abs(crps_dense(y, point) - 1.0) < 1e-12
assert abs(crps_quantile(y, np.full((1, 3), 4.0), [0.1, 0.5, 0.9]) - 0.8) < 1e-12  # central: 0,8 × |5 − 4|
assert abs(2 * pinball_by_level(y, point).mean() - 1.0) < 1e-12  # CRPS = 2 x pinball médio

real = np.array([5.0, 9.0, 4.0, 1.0, 6.0])
lo, hi = np.array([2.0, 3.0, 4.0, 2.0, 1.0]), np.array([8.0, 8.0, 7.0, 6.0, 9.0])
assert coverage_rate(real, lo, hi) == 0.6
assert abs(interval_width(lo, hi) - 5.2) < 1e-12
print("ok")
```

Isso prova que as contas à mão (partes A, B e C, com o 0,8 do CRPS central sem faixa) batem com as funções que o projeto usa de verdade. O placar real (seção 6) fica fora do bloco: o arquivo é refeito todo dia, e o bloco tem de continuar valendo amanhã.

## 6. No projeto de verdade

- **Cobertura servida:** NE eólica 0,761 e NE solar 0,745 nas 38 emissões de 13/10 a 21/11/2026 (`data/forecasts/scoreboard.csv` do commit `b300722a`, o placar de 2026-11-23: `git show b300722a:data/forecasts/scoreboard.csv`; colunas `coverage_q10_q90` e `n_issues`; o arquivo é refeito todo dia, então na versão atual os números andam; citado em `docs/results/conformal_no_climatology.md:30`). Fica abaixo do 0,80 nominal. Isso sozinho não diz se a faixa é estreita ou deslocada: no mesmo CSV, o real ficou abaixo da mediana em 0,586 das horas na eólica e em 0,708 na solar, contra 0,5 ideais (coluna `mediana (P y ≤ q50)`), o que sugere uma mediana alta demais, sobretudo na solar.
- **Quanto de ruído cabe nisso:** a eólica tem 912 horas nesse placar de 2026-11-23 (coluna `n_hours`). Se as horas fossem independentes, o erro-padrão de uma cobertura de 0,80 seria cerca de √(0,8 × 0,2 / 912) ≈ 0,013 (conta feita aqui). Mas as horas do mesmo dia andam juntas, então a incerteza real é maior. O pré-registro H149 chama essa cobertura de "descritiva" (`docs/results/conformal_no_climatology.md:29`), e o placar exige ~30 emissões para um primeiro número honesto (`src/evaluation/prospective.py:26-27` (`MIN_ISSUES`)).
- **O placar usa o CRPS central:** `src/evaluation/prospective.py:219` (`crps_quantile`) chama a função com `TAUS`, definido em `src/evaluation/prospective.py:25` (`TAUS`). O número do CSV (0,0322 na eólica) é central, dividido pela capacidade, e não se compara com o CRPS completo.
- **A faixa crua e a calibrada:** no backtest de 646 dias, o modelo `model_b` cobre 0,739 (solar) e 0,613 (eólica) antes de calibrar e 0,800 e 0,803 depois (`docs/results/operational_d1.md:32` e `docs/results/operational_d1.md:44`, colunas "cover raw" e "cover conformal"). Como e por que, na sessão 6.
- **A meta tem tolerância:** o estudo de calibração aceita 0,80 ± 0,02 (`docs/results/operational_d1.md:58`).

## 7. Perguntas de entrevista

**P1.** O que o CRPS mede que o MAE da mediana não mede?
**Resposta curta:** O MAE só olha o centro. O CRPS compara a distribuição inteira com o real, então pune faixa larga demais, estreita demais e deslocada. Para uma previsão de um número só, o CRPS completo vira o MAE (o central, 0,8 × MAE).

**P2.** A cobertura da eólica ficou em 0,761. A faixa está errada?
**Resposta curta:** Está abaixo do 0,80 prometido, mas isso sozinho não diz se a faixa é estreita ou deslocada: o real ficou abaixo da mediana em 0,586 das horas, e não em 0,5 (o placar de 2026-11-23, `data/forecasts/scoreboard.csv` no commit `b300722a`, coluna `mediana (P y ≤ q50)`). E são só 38 emissões, com as horas do mesmo dia andando juntas; o código do placar avisa que, com menos de ~90 dias, uma janela é dominada pela sorte do tempo (`src/evaluation/prospective.py:28-29` (`STABLE_DAYS`)). É um sinal, não um veredito.

**P3.** Por que o placar não compara o CRPS dele com o CRPS completo de outro lugar?
**Resposta curta:** O CRPS do placar integra só entre os níveis 0,1 e 0,9, com três pontos, então sai menor que o completo: para uma normal padrão, 0,460 contra 0,564, e a maior parte da diferença vem dos três pontos grosseiros, não das caudas (`src/evaluation/probabilistic.py:61-62` (`0.460`)). Só se compara com notas feitas com os mesmos níveis.

## 8. O que você decidiu aqui

- A faixa servida é q10–q90, de 80 %, e não de 90 %. Você defenderia 80 %? O que mudaria com 90 %?
  Onde está registrado: `scripts/operational_d1.py:152` (`ALPHA`), com a conta de que `ALPHA = 0.10` dá o intervalo central de 80 %.
- O placar usa o CRPS central de três níveis, e o CRPS completo fica para as sombras e o relatório de avaliação. Por que não usar só um dos dois?
  Onde está registrado: `src/evaluation/probabilistic.py:1-25` (`crps_dense`), `src/evaluation/probabilistic.py:49` (`crps_quantile`) e `src/evaluation/prospective.py:25` (`TAUS`).
- A cobertura solar conta só as horas de sol. Por que contar a noite distorceria o número?
  Onde está registrado: `src/evaluation/prospective.py:204` (`_daytime`).
- Aceitar 0,80 ± 0,02 como "calibrado". Você defenderia ± 0,02? O que mudaria com ± 0,05?
  Onde está registrado: `docs/results/operational_d1.md:58` (título da seção de calibração); compare com a faixa 0,75 a 0,85 do teste das usinas (`docs/results/advanced_d1.md:27`) e com 0,70 a 0,90 do portão do refit (`src/evaluation/promotion.py:24-27` (`Rule, exact`)).
