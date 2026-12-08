# Sessão 6: Calibração conformal

> Referências de código: `main` em `741103bc`. As linhas andam com o tempo; se uma não bater, procure pelo nome entre parênteses.

**Você vai entender:** como o projeto olha os erros recentes para alargar ou estreitar a faixa até ela acertar 80 %, e por que esses erros precisam vir do mesmo previsor. **Antes:** sessão 5.

## 1. A ideia em uma frase

A **calibração conformal** pega os erros que o modelo cometeu nos últimos dias, em cada hora do dia, e desenha a faixa de hoje em volta da mediana de modo que, se o futuro se parecer com esses erros, ela cubra 80 %.

## 2. Onde isso mora no código

- `src/models/d1.py:683` (`MondrianMedian`): o calibrador servido; guarda uma janela de resíduos por hora e devolve q10 e q90 calibrados.
- `src/models/d1.py:748-760` (`_offsets`): a regra de posto (o "(n+1)") que escolhe qual resíduo da janela vira a borda da faixa.
- `src/models/d1.py:730-739` (`gamma`): o passo da ACI, que ajusta o nível de erro de cada hora depois de cada acerto ou erro.
- `src/models/d1.py:1005` (`conformalize`): refaz a história dia a dia e só deixa o calibrador ver alvos já observados na hora da emissão.
- `scripts/operational_d1.py:175` (`make_calibrator`): fabrica o calibrador pelo nome; as constantes (janela 60, γ) estão logo acima, em `scripts/operational_d1.py:151-153` (`CONFORMAL_WINDOW`).
- `scripts/forecast_daily.py:318` (`_calibration_history`) e `scripts/forecast_plants.py:155` (`_calibration_history`): montam a história de previsões passadas que alimenta a janela (NE e usinas).

## 3. A intuição

**Por que os quantis crus do LightGBM erram a cobertura.** O modelo aprende q10 e q90 com dados do passado. Fora da amostra, com estação nova e tempo diferente, o erro real costuma ser maior do que o erro que ele viu no treino. Resultado medido no projeto: antes de calibrar, a faixa de 80 % cobre só 0,739 na solar e 0,613 na eólica (`docs/results/operational_d1.md:32` e `docs/results/operational_d1.md:44`, coluna "cover raw").

**Split conformal, em palavras.** "Split" quer dizer separar quem aprende de quem calibra: o modelo aprende com uma parte dos dados, e a faixa é ajustada com erros de dias que ele não viu. A receita:

1. Para cada hora, guarde os **resíduos** recentes (real menos mediana prevista).
2. Ordene os resíduos.
3. Pegue um resíduo baixo e um alto da lista (aqui, os postos da regra abaixo).
4. A faixa de hoje é a mediana de hoje mais esses dois resíduos.

Nada é suposto sobre a forma da curva de erro. Só se supõe que o futuro se parece com a janela.

**A regra do (n+1).** Com `n` resíduos na janela e `a` o nível de erro tolerado (0,2 para uma faixa de 80 %), o projeto usa `k_baixo = floor((n+1) × a / 2)` e `k_alto = ceil((n+1) × (1 − a / 2))` (`floor` arredonda para baixo e `ceil` arredonda para cima; `k` é o posto, isto é, a posição na lista ordenada, contando do 1). O "+1" conta o próprio dia que ainda vai acontecer. Se `k_baixo` dá 0 ou `k_alto` passa de `n` (com a = 0,2, isso acontece com menos de 9 resíduos), a borda é infinita: janela curta demais para prometer 80 %. Na faixa publicada, a borda de baixo infinita vira 0 MW, porque geração não é negativa (`src/models/d1.py:769-771` (`np.clip`)). Com n = 60, os postos são 6 e 55 (conta feita aqui). O estudo de calibração mediu que só essa correção já subia a cobertura cerca de 3 pontos percentuais (`docs/results/operational_d1.md:98`).

**Mondrian por hora.** **Mondrian** é calibrar cada grupo com a sua própria janela. Aqui o grupo é a hora-alvo: 5 h (pouca geração) e 12 h (muita) têm escalas de erro diferentes. Uma janela única para todas as horas (a linha `global` do estudo) cobre só 0,501 na solar e 0,681 na eólica; a mesma ideia por hora (a linha `current`) cobre 0,756 e 0,767 (`docs/results/operational_d1.md:81` e `docs/results/operational_d1.md:80`). O estudo conclui que as horas misturam escalas de erro (noite e meio-dia) e que a janela única piora muito (`docs/results/operational_d1.md:90-93`). O mesmo estudo avisa que o calibrador antigo já era por hora: o que subiu a cobertura foram os postos (n+1) e a ACI, explicada logo abaixo (`docs/results/operational_d1.md:97-101`).

**ACI (Adaptive Conformal Inference, Gibbs e Candès, 2021).** Cada hora tem o seu nível de erro `a`. Depois de cada hora realizada: `a ← a + γ × (0,2 − erro)` (lê-se: o novo `a` é o antigo mais γ vezes (0,2 − erro); γ, a letra grega "gama", é o tamanho do passo), onde erro vale 1 se o real caiu fora da faixa e 0 se caiu dentro. Um erro baixa `a` (faixa mais larga); um acerto sobe `a` um pouquinho (faixa mais estreita). É um **integrador que nunca esquece**: `a` é a soma de tudo o que aconteceu desde o começo, não só dos últimos 60 dias. Isso é bom para acompanhar mudança de estação e é a armadilha do exemplo vivo da seção 6.

**Por que os resíduos precisam vir do mesmo previsor.** A garantia da conformal vale se o resíduo de amanhã for "trocável" com os da janela (**permutabilidade**: embaralhar a ordem dos resíduos, o de amanhã junto, não muda nada estatisticamente; então o de amanhã tem a mesma chance de cair em qualquer um dos n + 1 postos da lista ordenada, e é daí que vem a regra do (n+1)). Numa série no tempo isso só vale de forma aproximada: há estação, há dias parecidos em sequência, e o refit mensal (`.github/workflows/refit-monthly.yml:38` (`cron`)) troca o modelo dentro da janela de 60 dias. Por isso o projeto soma a ACI, cuja garantia é outra: na média de longo prazo, a taxa de erro converge para o alvo mesmo sem permutabilidade (Gibbs e Candès, 2021). Misturar erros do modelo com erros de outro método quebra a suposição de um jeito que nem é aproximado.

## 4. Exemplo resolvido à mão

Números de brinquedo. Hora 12, mediana de hoje q50 = 10 MW, janela de n = 9 resíduos (em MW), na ordem em que chegaram: 2, −1, 5, 0, −3, 7, 1, 4, 2. Nível de erro a = 0,2.

**Parte A: a faixa.**

1. Ordenados: −3, −1, 0, 1, 2, 2, 4, 5, 7.
2. Postos: `k_baixo = floor(10 × 0,2 / 2) = floor(1) = 1` e `k_alto = ceil(10 × 0,9) = 9`.
3. Resíduo de posto 1: −3. Resíduo de posto 9: 7.
4. Faixa = 10 − 3 e 10 + 7. **q10 = 7 MW, q90 = 17 MW.**

**Parte B: um dia de climatologia entra na janela.** Troque o resíduo 7 por 40 (a climatologia errou feio, e esse erro não é do modelo).

1. Ordenados: −3, −1, 0, 1, 2, 2, 4, 5, 40. O posto 9 agora vale 40.
2. Faixa = 10 − 3 e 10 + 40. **q10 = 7 MW, q90 = 50 MW.** Um valor estranho sozinho esticou a borda de 17 para 50. Com n = 60 a borda de cima é o 55º resíduo: um valor estranho vai para o fim da lista e empurra a borda no máximo um posto acima, então o efeito direto é pequeno. O efeito que dura é pela ACI: o acerto ou erro desse dia entra no `a` (parte C) e fica lá.

**Parte C: o `a` da ACI.** Comece em a = 0,2 e γ = 0,005. Dez horas seguidas, alternando: acerto, erro, acerto, erro, e assim por diante (5 acertos e 5 erros).

1. Um acerto soma 0,005 × (0,2 − 0) = **+0,001**.
2. Um erro soma 0,005 × (0,2 − 1) = **−0,004**.
3. Total: 5 × 0,001 + 5 × (−0,004) = −0,015. **a = 0,185.**
4. Com n = 60, os postos passam de 6 e 55 para `floor(61 × 0,185 / 2) = 5` e `ceil(61 × 0,9075) = 56`: a faixa fica mais larga, como a taxa de erro de 50 % pede.

## 5. Confira com o código do projeto

```python
import pandas as pd
from models.d1 import MondrianMedian

def band(res, median=10.0):
    m = MondrianMedian(9, miscoverage=0.2)
    m.update(pd.DataFrame({"hour": 12, "y": [median + r for r in res], "q0.5": median}))
    lo, hi = m.interval(pd.DataFrame({"hour": [12], "q0.5": [median]}))
    return float(lo[0]), float(hi[0])

assert band([2, -1, 5, 0, -3, 7, 1, 4, 2]) == (7.0, 17.0)    # parte A
assert band([2, -1, 5, 0, -3, 40, 1, 4, 2]) == (7.0, 50.0)   # parte B

aci = MondrianMedian(60, miscoverage=0.2, gamma=0.005)
hit = pd.DataFrame({"hour": [12], "y": [10.0], "q0.5": [10.0], "conf_lo": [5.0], "conf_hi": [15.0]})
for row in [hit, hit.assign(y=20.0)] * 5:  # acerto, erro, acerto, erro...
    aci.update(row)
assert abs(aci.alpha(12) - 0.185) < 1e-12                    # parte C
for a, postos in [(0.2, (6.0, 55.0)), (0.185, (5.0, 56.0))]:  # seção 3 (n = 60) e parte C, passo 4
    w = MondrianMedian(60, miscoverage=a)
    w.update(pd.DataFrame({"hour": 12, "y": [float(r) for r in range(1, 61)], "q0.5": 0.0}))
    assert w._offsets(12) == postos  # resíduos 1..60: o de posto k vale k
print("ok")
```

Isso prova que a regra de postos e o passo da ACI do projeto (`MondrianMedian`) produzem as mesmas contas da mão: faixa 7 a 17, faixa 7 a 50 com o valor estranho, `a = 0,185`, e os postos 6 e 55 (n = 60, a = 0,2) e 5 e 56 (a = 0,185).

## 6. No projeto de verdade

- **Configuração servida:** janela de 60 resíduos por hora, `ALPHA = 0.10` (faixa de 80 %) e γ = 0,005, fixado antes e não ajustado no teste (`scripts/operational_d1.py:151-153` (`CONFORMAL_WINDOW`)). A solar usa `mondrian_median_aci_sunrise` e a eólica `mondrian_median_aci` (`scripts/operational_d1.py:172` (`CALIBRATOR`)).
- **O efeito da calibração:** a cobertura sobe de 0,739 e 0,613 (cru) para 0,800 e 0,803 (solar e eólica, `model_b`, 646 dias de backtest; `docs/results/operational_d1.md:32` e `docs/results/operational_d1.md:44`).
- **O calibrador servido não usa o q10 e o q90 crus.** Ele soma resíduos da mediana à mediana; os quantis crus só entram como escala nas horas 5 e 6 da solar (`scripts/operational_d1.py:168` (`SUNRISE_HOURS`); `src/models/d1.py:683` (`MondrianMedian`), parâmetro `normalised_hours`).
- **O exemplo vivo (H149):** quando a emissão normal não sai, o último recurso emite pela climatologia (hora × mês, com o mês vizinho de cada lado, nos últimos 365 dias), e essas linhas entram na janela como se fossem do modelo. Isso aconteceu em 2026-10-25 e 2026-11-08 nos logs do NE, e também em 2026-11-14 e 2026-11-15 nas usinas (`docs/results/conformal_no_climatology.md:22` e `docs/results/conformal_no_climatology.md:23`). Num replay da emissão de 23/11, a faixa da NE solar com esses dias é 6,45 % mais larga do que sem eles (1.760,33 contra 1.653,65 MW) (`docs/results/conformal_no_climatology.md:28`).
- **A correção planejada:** descartar as linhas com `served_by == "climatology"`, manter a janela de 60 dias do modelo (a janela volta um dia, não encolhe), filtrar também a história do `a` da ACI, e valer só daqui para frente (`docs/results/conformal_no_climatology.md:42-45`).
- **Estado do estudo:** é um pré-registro. O resultado ainda não foi rodado (`docs/results/conformal_no_climatology.md:94`, "Ainda não rodado"), e a cobertura do braço filtrado não foi vista em nenhuma emissão (`docs/results/conformal_no_climatology.md:33`, "Não visto"). Não conte a correção como feita.

## 7. Perguntas de entrevista

**P1.** Por que o projeto não publica o q10 e o q90 que o LightGBM entrega?
**Resposta curta:** Porque fora da amostra eles cobrem menos de 80 % (0,739 na solar e 0,613 na eólica no backtest). O calibrador olha os erros recentes de cada hora e ajusta a faixa até a cobertura chegar perto de 80 %.

**P2.** O que a ACI faz que a janela de 60 dias sozinha não faz?
**Resposta curta:** A janela só lembra dos últimos 60 resíduos e demora a acompanhar uma mudança de estação. A ACI soma todos os acertos e erros desde o começo e corrige o nível da faixa a cada hora realizada. Por isso ela também guarda o efeito de erros que já saíram da janela.

**P3.** Por que dias de climatologia na janela são um problema?
**Resposta curta:** Porque os resíduos da janela devem vir do mesmo previsor. A climatologia é outro método, com outro erro, e não é uma previsão fora da amostra do modelo. Esses dias distorcem a janela e, pela ACI, continuam distorcendo depois de saírem dela.

## 8. O que você decidiu aqui

- A janela é de 60 resíduos por hora (cerca de 2 meses). Você defenderia 60? O que mudaria com 30 ou com 365?
  Onde está registrado: `scripts/operational_d1.py:151` (`CONFORMAL_WINDOW`) e a discussão de deriva em `docs/results/operational_d1.md:99`.
- O γ da ACI é 0,005, fixado antes de olhar o teste. Por que fixar antes? O que mudaria com 0,02?
  Onde está registrado: `scripts/operational_d1.py:153` (`ACI_GAMMA`) e `docs/results/operational_d1.md:110` (sensibilidade de γ).
- Uma janela por hora (Mondrian) em vez de uma janela para todas as horas. Por que por hora, e por que não por hora e por nível de geração?
  Onde está registrado: `docs/results/operational_d1.md:81` (linha `global`), `docs/results/operational_d1.md:85` (linha `mondrian_median_aci`) e `docs/results/operational_d1.md:102-106` (grupos hora × nível: esparsos demais, rejeitados).
- No pré-registro H149, a janela não encolhe ao tirar a climatologia (volta um dia) e o filtro só vale daqui para frente. Você defenderia as duas escolhas? O que mudaria se o filtro valesse também para o passado?
  Onde está registrado: `docs/results/conformal_no_climatology.md:43` (item 2 de "A correção") e `docs/results/conformal_no_climatology.md:45` (item 4).
